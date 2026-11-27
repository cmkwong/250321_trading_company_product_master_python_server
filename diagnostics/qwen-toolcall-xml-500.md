# Ollama 500: `XML syntax error on line 12: element <function> closed by </parameter>`

## Conclusion (TL;DR)

The 500 is **not caused by any business tool and not by `ask_user`**. On the final turn,
qwen3.5 serialises the JSON output contract (`intent/answer/summary/plan/sql/
missing_data/risks`) as a **fake tool call** `<function=answer>`, and **omits the opening
`<parameter=answer>` tag** for the first (and longest) field. Ollama's qwen parser then hits a
`</parameter>` with no matching opener and its Go `encoding/xml` decoder raises
`element <function> closed by </parameter>`; Ollama converts that into HTTP 500 and drops the
whole generation.

## Verbatim raw model output (from Ollama TRACE, `OLLAMA_DEBUG=2`)

`source=qwen3coder.go:117 msg="qwen events parsed" events=[{raw: ...}]`:

```
 1|
 2| <function=answer>
 3| Found 62 product categories with no attributes assigned yet. The complete list includes:
 4|
 5| **Furniture Categories (30):**
 6| - Oven Mitts, Business Furniture, Dining Chair, Fabric Sofa, Dining Table, Coffee Table, Children's Dining Chair, Coat Rack, Shoe Rack, Computer Desk, Gaming Chair, Office Cabinet, Baby Crib, Office Desk, Folding Bed, Folding Chair, Massage Bed, Multi-purpose Folding Table, Simple Wardrobe, Inflatable Travel Pillow, Bean Bag Chair, Bed Rail, Dining Table Set, Floating Shelf, Salon Chair, Side Table, Shoe Changing Stool, Sofa Bed, Bookcase, Standing Desk, Lounge Chair
 7|
 8| **Kitchen & Dining Categories (32):**
 9| - Kitchen & Dining, Insulated Bottle, Food Storage Container, Plastic Cup, Ice Pack, Dining Plate, Cake Mold, Bowl, Placemat, Glass Cup, Spoon, Coffee Cup, Fruit Bowl, Baby Feeding Tableware, Cookware Set, Cooking Utensils, Ceramic Cup, Western Cutlery, Baking Paper, Wok, Cutlery Set, Tea Set Accessories, Ice Cube Tray, Wine Glass, Mug, Tea Set, Cutting Board, Vegetable Chopper, Straw Cup, Frying Pan, Teapot
10|
11| These categories currently have zero attributes assigned in the `master_product_category_attribute_assign` table.
12| </parameter>                       <-- NO matching <parameter=answer> opener
13| <parameter=summary>
14| Identified 62 product categories with no attribute assignments using a LEFT JOIN query between master_categories and master_product_category_attribute_assign tables.
15| </parameter>
16| <parameter=plan>
17| ["Queried master_categories and ...", "Used LEFT JOIN ...", ...]
18| </parameter>
19| <parameter=sql>
20| []
21| </parameter>
22| <parameter=missing_data>
23| []
24| </parameter>
25| <parameter=risks>
26| []
27| </parameter>
28| </function>
```

Note: the model wrote `<parameter=summary>`, `<parameter=plan>`, `<parameter=sql>`,
`<parameter=missing_data>`, `<parameter=risks>` correctly — **only the first field
(`answer`) lost its opening tag**, because after `<function=answer>` it started the long answer
text directly.

## Where the 500 comes from

Ollama `model/parsers/qwen3coder.go`:

- `transformToXML` rewrites `<name=value>` → `<name "value">` and escapes text between
  recognised `<function>/<parameter>` tags; it only tracks parameter depth to protect a
  `</function>` inside a parameter. A `</parameter>` with no recognised opener is passed
  through untouched.
- `parseToolCall` then does `xml.Unmarshal(..., &XMLFunctionCall)`; the stray `</parameter>`
  makes the decoder report `element <function> closed by </parameter>`.
- Any parse error → `slog.Warn("qwen tool call parsing failed")` → HTTP 500; no partial
  content is returned to the client, so LangChain's `graph.call_model` raises `ResponseError`
  and the whole turn aborts.

The tool name `answer` is **not validated** against the bound tools (name lookup only supplies
parameter types), which is why removing individual tools never fixed it.

## Why earlier calls were fine

For *real* tool calls (`list_master_tables`, `get_master_table_schema`, `build_product_sql`,
`execute_select_query`) the model emits well-formed `<parameter=...>` openers. The drift only
happens when, on the final turn, it tries to express the **answer contract** as a tool call and
drops the first opener.

## Reproduction

```
cd 250321_trading_company_product_master_python_server
python diagnostics/replay_toolcall_xml_failure.py
# -> CHARS 34494 ; ERR ResponseError status= 500 ; XML syntax error on line 12 ...
```

Requires the Node product-master API + Ollama `qwen3.5` running. Deterministic at temperature 0.

## Fix direction (recommended)

Catch `ollama.ResponseError` (status 500, message contains `XML syntax error`) in
`graph.call_model` and retry the **same** message list with `model.invoke(messages)` (no tools
bound). With tools removed the model emits a plain JSON object (verified: valid
`{"intent":"answer","answer":...}`). A plain re-run with tools is useless — the output is
deterministic and fails again.

## Capture procedure (to re-run)

1. `Stop-Process -Name 'ollama app','ollama' -Force`
2. `$env:OLLAMA_DEBUG='2'; Start-Process "$env:LOCALAPPDATA\Programs\Ollama\ollama app.exe"`
3. run `replay_toolcall_xml_failure.py`
4. `python diagnostics/extract_trace.py`
5. restore: stop app, relaunch without `OLLAMA_DEBUG`.
