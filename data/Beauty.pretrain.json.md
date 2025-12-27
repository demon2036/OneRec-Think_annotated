# Beauty.pretrain.json 说明（sidecar）

## 1) 文件用途

`Beauty.pretrain.json` 提供商品元数据（标题/品类/SID 等），被 `data/` 下的数据生成脚本用于：

- `generate_training_data.py`：拼接“sid + title + categories”的历史描述（对齐训练）
- `generate_sid_prediction_data.py`：仅抽取 `sid` 构造 SID-only 推荐预测数据
- `generate_RA_data.py`：拼接“sid + title + categories”的历史描述，并保留 groundtruth 的 title/categories 用于 RA 监督

## 2) 顶层结构（Schema）

顶层是一个 **JSON object（dict）**，键为 `item_id`（字符串），值为一个商品字典：

```json
{
  "<item_id>": {
    "title": "<商品标题>",
    "description": "<商品描述，可能包含换行>",
    "categories": "<层级品类字符串>",
    "sid": "<|sid_begin|><s_a_...><s_b_...><s_c_...><s_d_...><|sid_end|>"
  }
}
```

### 字段含义

- `title`：商品标题（字符串）
- `description`：商品描述（字符串，可能很长、包含换行）
- `categories`：品类层级（以 `" > "` 连接的单字符串）
- `sid`：SID token 序列（特殊 token 串，用于建模）

> 备注：脚本只用到 `sid/title/categories`，`description` 在本仓库的数据生成脚本中 **未直接使用**。

## 3) 最小示例（结构示意）

```json
{
  "100": {
    "title": "Example Shampoo",
    "description": "Example description...",
    "categories": "Beauty > Hair Care > Shampoo",
    "sid": "<|sid_begin|><s_a_1><s_b_2><s_c_3><s_d_4><|sid_end|>"
  },
  "101": {
    "title": "Example Conditioner",
    "description": "Example description...",
    "categories": "Beauty > Hair Care > Conditioner",
    "sid": "<|sid_begin|><s_a_5><s_b_6><s_c_7><s_d_8><|sid_end|>"
  }
}
```

## 4) 被消费的方式（与脚本的对应关系）

- `generate_training_data.py`
  - 对每个 item_id 取 `sid/title/categories`
  - 拼接成：`{sid}, its title is "{title}", its categories are "{categories}"`
  - 生成 `description` 字段（无 groundtruth）

- `generate_sid_prediction_data.py`
  - 对每个 item_id 只取 `sid`
  - `description` 仅拼接 sid；`groundtruth` 是最后一个 sid

- `generate_RA_data.py`
  - 对每个 item_id 取 `sid/title/categories`
  - `description` 拼接“sid+title+categories”
  - `groundtruth/title/categories` 取自最后一个 item

## 5) 常见坑 / 注意事项

- **key 是字符串**：`item_id` 看起来像数字，但 JSON key 实际是字符串，读取后应按字符串访问。
- **字段可能缺失**：某些 item 可能缺少 `sid` 或 `title/categories`。
  - 脚本中缺失 `sid` 会直接跳过该 item。
  - `generate_training_data.py` 会在 `sid/title/categories` 任一缺失时跳过该 item。
- **description 可能很长**：建议不要在内存中打印完整 description 字段。
- **categories 是单字符串**：不是数组，分层级需要按 `" > "` 分割。

