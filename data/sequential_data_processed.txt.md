# sequential_data_processed.txt 说明（sidecar）

## 1) 文件用途

`sequential_data_processed.txt` 是用户交互序列数据的纯文本版本。
`data/` 下的所有数据生成脚本都依赖它来构造训练样本：

- `generate_training_data.py`
- `generate_sid_prediction_data.py`
- `generate_RA_data.py`

## 2) 行格式（Schema）

**每一行表示一个用户的交互序列**，由空格分隔：

```
<user_id> <item_id_1> <item_id_2> <item_id_3> ...
```

- `user_id`：用户 ID（字符串）
- `item_id_k`：商品 ID（字符串）

> 脚本使用 `line.split()`，因此多个空格或制表符也能被正确处理。

## 3) 顺序假设（非常重要）

脚本默认 **序列末尾是最近一次交互**，并通过“尾部截断”构造训练/验证/测试：

- `generate_training_data.py`
  - train：去掉最后 2 个 item
  - val：去掉最后 1 个 item
  - test：完整序列

- `generate_sid_prediction_data.py` / `generate_RA_data.py`
  - train：去掉最后 2 个 item，再用剩余最后 1 个当 groundtruth
  - val：去掉最后 1 个 item，再用剩余最后 1 个当 groundtruth
  - test：不截断，直接用最后 1 个当 groundtruth

因此，如果你的序列不是“按时间顺序从旧到新”，模型训练会被误导。

## 4) 最小示例

文件片段：

```
1 1 2 3 4 5 6 7 8
2 9 10 11 12 13 14 15 16 17 18 19 20
```

含义：
- 用户 `1` 的交互序列是 `1,2,3,4,5,6,7,8`
- 用户 `2` 的交互序列是 `9,10,11,12,13,14,15,16,17,18,19,20`

## 5) 常见坑 / 注意事项

- **无表头**：文件没有 header 行。
- **ID 可能是字符串**：即便是纯数字，也应当作为字符串处理。
- **短序列会被跳过**：
  - 长度 <= 1 时无法生成样本
  - 在推荐预测数据中，长度太短会导致 train/val/test 样本缺失
- **依赖 Beauty.pretrain.json**：item_id 必须能在 `Beauty.pretrain.json` 中查到，否则会被跳过

