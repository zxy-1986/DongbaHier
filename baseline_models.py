"""
Baseline模型（与 joint 逻辑对齐版本）
- 统一输出：句级分数 sent_scores[S]、字级分数 char_scores[N]
- 评估端将：
  1) 句级：对 sent_scores 排序与 sentence_labels 比较
  2) 句内：按 char_to_sentence_idx 分组，对每组的 char_scores 排序，与组内真实顺序比较
  3) 全局：先按句级排序，再句内排序，拼接得到全局顺序，与 char_labels 比较
"""

from typing import Dict
import torch
import torch.nn as nn
import numpy as np


# --------------------------
# 工具：从 bbox 计算中心
# --------------------------
def _centers_from_bboxes(bboxes: np.ndarray):
    # bboxes: [N,4] -> centers: [N,2]
    return (bboxes[:, :2] + bboxes[:, 2:]) / 2.0


# --------------------------
# 规则基线
# --------------------------
class RuleBasedBaseline:
    """
    规则：默认"从右到左、从上到下"（可切换）
    - 句级：按句框中心排序
    - 字级：在各句内按字框中心排序
    - 全局：先句级，再句内，拼接
    """
    def __init__(self, rule_type: str = 'right_to_left'):
        self.rule_type = rule_type

    def _order_indices(self, centers: np.ndarray) -> np.ndarray:
        # 返回排序后的索引（小 -> 大为阅读顺序）
        if self.rule_type == 'right_to_left':
            # x大->小；y小->大
            return np.lexsort((centers[:, 1], -centers[:, 0]))
        elif self.rule_type == 'left_to_right':
            return np.lexsort((centers[:, 1], centers[:, 0]))
        elif self.rule_type == 'top_to_bottom':
            # y小->大；x大->小（竖排右列优先）
            return np.lexsort((-centers[:, 0], centers[:, 1]))
        else:
            raise ValueError(f"Unknown rule_type: {self.rule_type}")

    def forward(self, batch: Dict) -> Dict:
        # 句级得分（用排序位置当"分数"即可；评估时只看相对次序）
        sb = batch['sentence_bboxes']  # [S,4]
        cb = batch['char_bboxes']      # [N,4]
        cs = batch['char_to_sentence_idx']  # [N]

        if isinstance(sb, torch.Tensor):
            sb_np = sb.detach().cpu().numpy()
        else:
            sb_np = np.asarray(sb)
        if isinstance(cb, torch.Tensor):
            cb_np = cb.detach().cpu().numpy()
        else:
            cb_np = np.asarray(cb)
        cs_np = cs.detach().cpu().numpy()

        # 句级排序
        s_centers = _centers_from_bboxes(sb_np)
        s_order = self._order_indices(s_centers)
        # 用"排序名次"作为可比较的分数
        sent_scores = np.empty_like(s_order, dtype=np.float32)
        sent_scores[s_order] = np.arange(len(s_order), dtype=np.float32)

        # 字级：按句分组的名次（组内同理）
        char_scores = np.zeros((cb_np.shape[0],), dtype=np.float32)
        for sid in np.unique(cs_np):
            idx = np.where(cs_np == sid)[0]
            if len(idx) == 0:
                continue
            centers = _centers_from_bboxes(cb_np[idx])
            c_order = self._order_indices(centers)
            # 组内用名次作为分数
            tmp = np.empty_like(c_order, dtype=np.float32)
            tmp[c_order] = np.arange(len(c_order), dtype=np.float32)
            char_scores[idx] = tmp

        return {
            'sent_scores': torch.from_numpy(sent_scores),   # [S]
            'char_scores': torch.from_numpy(char_scores)    # [N]
        }

    __call__ = forward


# --------------------------
# 仅位置 MLP（两头：句/字）
# --------------------------
class PositionOnlyBaseline(nn.Module):
    """
    两个独立 MLP：
      - sentence_head: sentence_bboxes -> sent_scores[S]
      - char_head:     char_bboxes     -> char_scores[N]
    """
    def __init__(self, hidden_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        def mlp(in_dim=4, hd=hidden_dim, dp=dropout):
            return nn.Sequential(
                nn.Linear(in_dim, hd), nn.ReLU(), nn.Dropout(dp),
                nn.Linear(hd, hd // 2), nn.ReLU(), nn.Dropout(dp),
                nn.Linear(hd // 2, 1)
            )
        self.sentence_head = mlp()
        self.char_head = mlp()

    def forward(self, batch: Dict) -> Dict:
        sb = batch['sentence_bboxes']  # [S,4]
        cb = batch['char_bboxes']      # [N,4]
        sent_scores = self.sentence_head(sb).squeeze(-1)   # [S]
        char_scores = self.char_head(cb).squeeze(-1)       # [N]
        return {'sent_scores': sent_scores, 'char_scores': char_scores}


# --------------------------
# 直接回归名次的 MLP（两头：句/字）
# --------------------------
class PositionMLPRegressor(nn.Module):
    """
    与 PositionOnlyBaseline 架构相同，只是强调"名次回归"的用法，
    实际上也是输出一个可排序的标量分数。
    """
    def __init__(self, hidden_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        def mlp(in_dim=4, hd=hidden_dim, dp=dropout):
            return nn.Sequential(
                nn.Linear(in_dim, hd), nn.ReLU(), nn.Dropout(dp),
                nn.Linear(hd, hd // 2), nn.ReLU(), nn.Dropout(dp),
                nn.Linear(hd // 2, 1)
            )
        self.sentence_head = mlp()
        self.char_head = mlp()

    def forward(self, batch: Dict) -> Dict:
        sb = batch['sentence_bboxes']
        cb = batch['char_bboxes']
        sent_scores = self.sentence_head(sb).squeeze(-1)
        char_scores = self.char_head(cb).squeeze(-1)
        return {'sent_scores': sent_scores, 'char_scores': char_scores}


# --------------------------
# 字级 Self-Attention + 句级 MLP
# --------------------------
class CharAttentionMLP(nn.Module):
    """
    - 句级：简单 MLP
    - 字级：先 MLP 编码，再 Multihead Self-Attention，然后 MLP 输出分数
    """
    def __init__(self, hidden_dim: int = 128, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        # sentence head
        self.sentence_head = nn.Sequential(
            nn.Linear(4, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )
        # char encoder + self-attn + out
        self.char_enc = nn.Sequential(nn.Linear(4, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        self.self_attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads,
                                               dropout=dropout, batch_first=True)
        self.char_out = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, batch: Dict) -> Dict:
        sb = batch['sentence_bboxes']  # [S,4]
        cb = batch['char_bboxes']      # [N,4]

        sent_scores = self.sentence_head(sb).squeeze(-1)   # [S]

        enc = self.char_enc(cb).unsqueeze(0)               # [1,N,H]
        attn_out, _ = self.self_attn(enc, enc, enc)        # [1,N,H]
        attn_out = attn_out.squeeze(0)                     # [N,H]
        char_scores = self.char_out(attn_out).squeeze(-1)  # [N]

        return {'sent_scores': sent_scores, 'char_scores': char_scores}


def get_model(model_name: str, config: dict = None):
    if config is None:
        config = {}
    name = model_name.lower()
    if name == 'rule_based':
        return RuleBasedBaseline(rule_type=config.get('rule_type', 'right_to_left'))
    if name == 'position_only':
        return PositionOnlyBaseline(hidden_dim=config.get('hidden_dim', 128),
                                    dropout=config.get('dropout', 0.1))
    if name == 'position_regressor':
        return PositionMLPRegressor(hidden_dim=config.get('hidden_dim', 128),
                                    dropout=config.get('dropout', 0.1))
    if name == 'char_attention_mlp':
        return CharAttentionMLP(hidden_dim=config.get('hidden_dim', 128),
                                num_heads=config.get('num_heads', 4),
                                dropout=config.get('dropout', 0.1))
    raise ValueError(f"Unknown model: {model_name}")
