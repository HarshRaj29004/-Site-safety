# OSHA Narrative Annotation Guide

Annotate the incident described in each narrative using **only** evidence present in that narrative text. Do not inspect `data/processed/test_150_hidden_codes.csv` or use outside assumptions (zero data leakage).

- **Annotator 1** labels all 150 records in `data/annotations/annotator_1_150.csv`.
- **Annotator 2** independently labels the 50-record overlap subset in `data/annotations/annotator_2_50.csv`.
- Keep one row per `Record_ID` and do not alter `Record_ID` or `narrative`.

| Field | What to record | Rules and examples |
|---|---|---|
| `primary_cause` | The main event that directly caused the injury. | Choose one: `Fall from height`, `Struck-by object/equipment`, `Caught-in/between`, `Electrocution`, `Trench/collapse`, `Overexertion/Heat`, or `Other`. Select the initiating injury event, not a contributing condition. |
| `work_activity` | A concise, normalized verb–noun phrase for the work underway. | Use lower-case wording such as `steel erection`, `trench excavation`, or `scaffolding assembly`. Do not add a task that the narrative does not support. |
| `equipment_involved` | The equipment directly involved in the incident. | Use a concise item such as `crane`, `ladder`, `scaffold`, `forklift`, or `power saw`. Use `none` only when the narrative identifies no equipment involved; otherwise use `not stated` if it is unclear. |
| `missing_control` | The absent or failed engineering, administrative, or PPE control supported by the narrative. | Examples: `fall arrest harness/guardrail`, `trench shoring`, `lockout/tagout`, or `spotter/exclusion zone`. Do not present a control as missing unless the narrative supports that conclusion; use `not stated` when the control status cannot be determined. |

Use the listed `primary_cause` labels consistently. For text fields, use short, specific phrases and consistent wording. Use `Other` for a cause outside the listed classes or where the narrative does not support a more specific class. Keep labels blank only while a record has not yet been annotated.
