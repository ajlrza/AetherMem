# MemoryGate Documentation

The following is the main module from the MemoryGate Package:

- `focusmem.py`

---

# Dataclasses

## `Coordinates` **dataclass (slots)**
> Simple x/y pair used to address the memory space.

| Field | Type | Description |
| :--- | :--- | :--- |
| `x` | `int` | Context importance coordinate. |
| `y` | `int` | Context relevance coordinate. |

---

## `Mem` **dataclass (slots)**
> Core data structure of FocusMem. In the docs, `Mem` and "CurrentMem" are used synonymously.

| Attribute | Type | Description |
| :--- | :--- | :--- |
| `context_importance` | `int \| list[int]` | x point; dictates how important the focused attention is. |
| `context_relevance` | `int \| list[int]` | y point; dictates how relevant the focused attention is. |
| `focused_attention` | `str` | The string message held as attention. |
| `score` | `int` | Relevance score; fresh memories are pushed with `100.0` and decayed over time. |

---

# Schema Constant

## `SCHEMA`
> Module-level JSON schema (OpenAI structured-output style, `strict: True`, name `attention_update`). Requires the model to return `output` (str), `attention` (bool), `x` (number, 0.00–1.00, within 0–50, no scientific notation/NaN/text), and `y` (same constraints). `additionalProperties: False`.

---

## `decay_compute()` **module function**
> Applies exponential decay to an attention score based on elapsed time: `score * exp(-decay_rate * Δt)`.

| Parameter | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `current_attention_score` | `float` | Yes | Score to decay. |
| `last_timestamp` | `float` | Yes | Unix timestamp of the last evaluation. |
| `decay_rate` | `float` | Yes | Decay coefficient. |

**Returns:** `float` (decayed score) or `Literal[False]` when elapsed time is ≤ 0 (no decay warranted yet).

---

## `decay()` **module function**
> Compares the current attention against the anchor `Mem` and applies decay to whichever attention scores higher, handling all four cases: single `Mem` vs single, list vs single, single vs list, and list vs list. Mems sharing a coordinate are decayed together since their value lies in compounding focused attention, not score variability. When list lengths match (diff of 0), it iterates pairwise; otherwise it iterates over the anchor list. Scores that decay to ≤ 0 can cause the anchor key to be popped from memory.

| Parameter | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `anchor` | `tuple[str, Mem \| list[Mem]]` | Yes | The last `(coordinate_key, Mem)` entry in memory. |
| `current_mem` | `dict[str, Mem \| list[Mem]]` | Yes | The full current memory mapping. |
| `xy` | `Coordinates` | Yes | Current x/y coordinate. |
| `time` | `float` | Yes | Last timestamp used for decay. |
| `rate` | `float` | Yes | Decay rate coefficient. |

**Returns:** the updated `current_mem` dict in the non-list try-branch; otherwise updates in place (implicit `None`).

---

# `Gate`
> Main controller class managing the coordinate-keyed attention memory, schema-driven LLM responses, and score decay. Uses `__slots__`.

#### Class Initialization Parameters

| Parameter | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `decay_rate` | `float` | Yes | Coefficient passed to the decay computation. |

**Instance state:** `current_mem` (empty dict on init), `attention_count` (0 on init), `time` (0.0), `decay_rate`.

---

### `attach(deep_memory: bool = False)`
> Refreshes the internal timestamp (`self.time`) and returns the current attention anchor for the session, or the whole memory for deep retrieval.

**Return Value**

| Type | Description |
| :--- | :--- |
| `None` | Memory is empty; the gate should skip adding it to the API schema. |
| `tuple[str, Mem \| list[Mem]]` | First `(key, Mem)` row of `current_mem`, the session's attention anchor (default). |
| `dict[str, Mem \| list[Mem]]` | The full memory space when `deep_memory=True`. |

---

### `process(agent_response)`
> Parses the LLM's structured-output `ChatCompletion` (via `orjson`), validates the `x`/`y` coordinates, and pushes attention if the attention flag is true.

- Rejects non-dict payloads (`return False`).
- Validates coordinates: must be float-castable, not NaN, not infinite (prints the offending value(s) from a truth table and returns `False`).
- Rejects scientific-notation values (any `"e"`/`"E"` in the coordinate strings, returns `False`).
- Structures coordinates into `Coordinates`, then returns early if `attention` is `False`; otherwise calls `push_attention()`.

| Parameter | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `agent_response` | `ChatCompletion` | Yes | OpenAI-style completion whose `choices[0].message.content` is JSON matching `SCHEMA`. |

**Returns:** `None` on success or when attention is False, `False` on validation failure.

---

### `push_attention(attention, xy)`
> Registers a new focused attention into the memory space, keyed by `"{x},{y}"`, and then runs decay against the current anchor.

- If the coordinate key is new: stores a single `Mem` with `score=100.0`, increments `attention_count`.
- If the key already exists: groups the new attention with existing mems at that coordinate into a list.
- Finally calls module-level `decay()` against the last memory anchor (an empty memory prints a warning and skips decay).

| Parameter | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `attention` | `str` | Yes | The attention context string to remember. |
| `xy` | `Coordinates` | Yes | Validated coordinate pair. Returns `False` if not a `Coordinates` instance. |

**Returns:** `None` on success, `Literal[False]` on invalid input.

---