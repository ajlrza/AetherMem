import time, math, orjson, math
import numpy as np
from typing import Literal, Any
from oai_template import ChatCompletion
from dataclasses import dataclass, field

@dataclass(slots=True)
class Coordinates():
    x: int
    y: int

@dataclass(slots=True)
class Mem():
    """
    Core data structure of FocusMem.

    Attributes:
        context_importance: x point, dictates how important the focused attention is
        context_relevance: y point, dictates how relevant the focused attention is
        focused_attention: The string message as attention
        score: Relevance score computation

    Examples:

        >>> Mem(
        ...      context_importance=1,
        ...      context_relevance=2,
        ...      focused_attention="Test",
        ...      score=100,
        ...    )
        ... }
    """

    context_importance: int | list[int]
    context_relevance: int | list[int] 
    focused_attention: str
    score: int

"""
The gate anchor that uses FocusMem's core mem dataclass.
It is the internal focused memory of the agent

Attributes:
current_memory_space: A dictionary-based structure for coordinate mapping of mem data.

Examples:

>>> {
...     "1,2": [
...         Mem(
...             context_importance=1,
...             context_relevance=2,
...             focused_attention="Test",
...             score=100,
...         ),
...     ],
... },
... {
...     "1,2": [
...         Mem(
...             context_importance=1,
...             context_relevance=2,
...             focused_attention="Test",
...             score=100,
...         ),
...         Mem(
...             context_importance=1,
...             context_relevance=2,
...             focused_attention="Test Again",
...             score=100,
...         ),
...     ],
... },

"""

### Mem & CurrentMem are synonymous in documentation for better understanding, refer to them at the same time.

SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "attention_update",
        "description": "Attention to the user's message, its context relevance and importance and based on previous attention.",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "output": {
                    "type": "string",
                    "description": "Response to user."
                },
                "attention": {
                    "type": "boolean",
                    "description": "True or False only. Do not capitalize as True/False if outputting raw JSON. Focus on this output or not = context"
                }, 
                "x": {
                    "type": "number",
                    "description": "context importance coordinate. Must be a plain decimal number between 0.00 and 1.00 (e.g., 0.55) and within 0-50. Do not use scientific notation, NaN, or text. X coordinate -> Memory Space"
                },
                "y": {
                    "type": "number",
                    "description":  "context relevance coordinate. Must be a plain decimal number between 0.00 and 1.00 (e.g., 0.55) and within 0-50. Do not use scientific notation, NaN, or text. Y coordinate -> Memory Space"
                },
            },
            "required": ["output", "attention", "x", "y"],
            "additionalProperties": False,
        }
    }
}

# -----------------------------------------------------------------------------------------------------------------------------

def _unified_anchor(param: Literal["context_importance", "context_relevance"], current_anchor: list | tuple[str, Mem | list[Mem]]):

    if isinstance(current_anchor, list):
        if isinstance(current_anchor, Mem):
            return current_anchor[param]
        elif isinstance(current_anchor, list):
            pass



def compute_attention(anchor: Mem | list[Mem], current_mem: dict[str, Mem], coordinates: Coordinates) -> Coordinates:

    if (len(current_mem.items()) == 0):
        return coordinates
    elif (coordinates.x == coordinates.y):
        return coordinates

    # We compute based on their X - context importance, and Y - context relevance, 
    # so we assume context importance has a relationship with context relevance
    
    dot = coordinates.x * (
            _unified_anchor('context_importance', anchor)
        ) + coordinates.y * (
            _unified_anchor('context_relevance', anchor)
        )
    
    magnitude_importance = math.sqrt((coordinates.x ** 2) + (coordinates.y ** 2))
    magnitude_relevance = math.sqrt(
        (
            _unified_anchor('context_importance', anchor)
        ) + 
        (
            _unified_anchor('context_relevance', anchor)
        )
    )
    
    similarity = dot / (magnitude_importance * magnitude_relevance)

    # REPLACE WITH DEEP LEARNING INSPIRED MATH, kind of like it's like some sort of external-application of pre and post training math

    difference = ((coordinates.x - _unified_anchor('context_importance', anchor))) + ((coordinates.y - _unified_anchor('context_relevance', anchor)))
    attention_equation = similarity * difference

    if (attention_equation == 0 or attention_equation == 1 or np.isnan(attention_equation)):
        
        return coordinates

    elif (attention_equation > 1):

        return Coordinates(
            x=coordinates.x - anchor[1].context_importance,
            y=coordinates.y - anchor[1].context_relevance
            )

    elif (attention_equation < 1):
        
        return Coordinates(
            x=coordinates.x - anchor[1].context_importance - difference,
            y=coordinates.y - anchor[1].context_relevance - difference
        )

def decay_compute(current_attention_score: float, last_timestamp: float, decay_rate: int) -> Literal[False] | float:
        """
        Applies exponential decay to the working memory based on elapsed time.
        """
        current_time = time.time()
        time_delta_seconds = current_time - last_timestamp
        decay_factor = 0

        if (time_delta_seconds <= 0):
            print("Elapsed time does not warrant exponential decay yet.")
            return False
        elif (time_delta_seconds > 0):
            decay_factor = np.exp(-decay_rate * time_delta_seconds)

        decayed_current_attention = current_attention_score * decay_factor
        
        return decayed_current_attention

# -----------------------------------------------------------------------------------------------------------------------------

class Gate:

    current_mem: dict[str, Mem | list[Mem]]
    attention_count: int
    time: float
    decay_rate: float

    __slots__ = ['current_mem', 'attention_count', 'time', 'decay_rate']
     
    def __init__(self, decay_rate: float):
        
        self.current_mem = {}
        self.attention_count = 0
        self.time = 0.0
        self.decay_rate = decay_rate

    def attach(self, deep_memory: bool = False) -> None | dict[str, Mem | list[Mem]] | tuple[str, Mem | list[Mem]]:

        self.time: float = time.time()

        if (len(self.current_mem.items()) == 0):
            # If none, gate object should skip adding it to the API schema.
            return None

        if (deep_memory):
            return self.current_mem

        # Return the first row in the 2D array via dictionary,
        # first row is the attention anchor for the current session

        return list(self.current_mem.items())[0]

    def process(self, agent_response: ChatCompletion) -> None | bool:
        '''
            The LLM has a system prompt that must determine on its own whether
            to focus on its current response, by outputting a schematic response
        '''
 
        new_attention = orjson.loads(agent_response.choices[0].message.content)

        if not isinstance(new_attention, dict):
            print(f"{new_attention} is not a dictionary object.")
            return False

        x: Any = new_attention["x"]
        y: Any = new_attention["y"]

        try:
            float(x)
            float(y)

            is_x_nan: bool = math.isnan(float(x))
            is_y_nan: bool = math.isnan(float(y))

            is_x_inf: bool = math.isinf(float(x))
            is_y_inf: bool = math.isinf(float(y))

            x_bad = is_x_nan or is_x_inf
            y_bad = is_y_nan or is_y_inf

            # Truth table
            bad_val = y if not x_bad and y_bad else (x if not y_bad and x_bad else ((x,y) if x_bad and y_bad else None))

            if (bad_val):
                print(f"Invalid coordinate: {bad_val}")
                return False

        except Exception as e:
            print(f"Invalid coordinate: {e}")
            return False

        if (("e" in str(x) or "E" in str(x)) or ("e" in str(x) or "E" in str(x))):

            exp_val = x if ("e" in str(x) or "E" in str(x)) else y

            print(f"Exponential floating point value: {exp_val}")
            return False

        xy: Coordinates = Coordinates(x=x, y=y)

        if (isinstance(xy, Coordinates)):
            print("X and Y coordinates has been structured into dataclass.")
        else:
            print("X and Y coordinates is not structured into dataclass.")

        if (new_attention["attention"] == False):
            return
        
        self.push_attention(new_attention["output"], xy)

    def push_attention(self, attention: str, xy: Coordinates) -> None | Literal[False]:

        '''
            Pushing to the attention space is what makes the LLM agent remember what to remember on,
            and rely on for context during roleplays.
        '''

        if not isinstance(xy, Coordinates):
            print(f"{xy} is not a Coordinate object.")
            return False

        # Per attention push to memory, check the current attention anchor and it's score to decay.
        anchor: tuple[str, Mem | list[Mem]] = None
        decay_anchor: bool = False

        try:
            anchor = list(self.current_mem.items())[-1]
        except:
            print("No memory anchor, the memory is empty at the moment.")

        # Fresh memory, not yet decayable so return early.
        if (f"{xy.x},{xy.y}" not in self.current_mem.keys()):

            self.current_mem[f"{xy.x},{xy.y}"] = Mem(
                context_importance=xy.x,
                context_relevance=xy.y,
                focused_attention=attention,
                score=100.0
            )
            self.attention_count += 1
            return

        # An instance if the llm judges it the same as the other,
        # we will group them instead
        elif (f"{xy.x},{xy.y}" in self.current_mem.keys()):

            orig_holder = self.current_mem[f"{xy.x},{xy.y}"]
            merged: list[Mem] = []

            merged.append(orig_holder)
    
            new_mem = Mem(
                context_importance=xy.x,
                context_relevance=xy.y,
                focused_attention=attention,
                score=100.0
            )

            merged.append(new_mem)
            self.current_mem[f"{xy.x},{xy.y}"] = merged

            self.attention_count += 1

        current_attention: Mem | list[Mem] = self.current_mem[f"{xy.x},{xy.y}"]

        # If anchor exists, check current score and decay
        if (anchor and len(self.current_mem) > 1):

            # Assume both the anchor mem and current_mem are not list by wrapping around try-except
            try:
                decay_anchor: bool = current_attention.score > anchor[1].score
            except:
                # The list of mems will be decayed the same, as they're under the same context importance and relevance.
                # Such that, their value lies within compounding the focused attention, rather than variability of scores.
                if (isinstance(current_attention, list) and isinstance(anchor[1], Mem)):

                    for mem in current_attention:

                        decay_anchor: bool = anchor[1].score > mem.score
                        mem.score = decay_compute(mem.score, self.time, self.decay_rate) if decay_anchor else mem.score
                        self.current_mem[anchor[0]].append(mem)

                elif (isinstance(anchor[1], list) and isinstance(current_attention, Mem)):

                    for mem in anchor[1]:

                        decay_anchor: bool = current_attention.score > mem.score
                        mem.score = decay_compute(mem.score, self.time, self.decay_rate) if decay_anchor else mem.score
                        self.current_mem[anchor[0]].append(mem)

                # If both anchor mem and current_mem are lists, branch by their list of Mem count
                elif (isinstance(current_attention, list) and isinstance(anchor[1], list)):

                    # Check for diff in count
                    mem_diff_n: int = len(current_attention) - len(anchor[1])
            
                    if (mem_diff_n == 0):

                        for i in range(mem_diff_n + 1):

                            decay_anchor: bool = current_attention[i].score > anchor[1][i].score
                            anchor[1][i].score = decay_compute(anchor[1][i].score, self.time, self.decay_rate) if decay_anchor else anchor[1][i].score
                            self.current_mem[anchor[0]].append(anchor[1][i])

                    elif (mem_diff_n != 0):

                        for i in range(len(anchor[1])):

                            decay_anchor: bool = current_attention[i].score > anchor[1][i].score
                            anchor[1][i].score = decay_compute(anchor[1][i].score, self.time, self.decay_rate) if decay_anchor else anchor[1][i].score
                            self.current_mem[anchor[0]].append(anchor[1][i])

                return

            anchor_attention_decay: float | None = decay_compute(anchor[1].score, self.time, self.decay_rate) if decay_anchor else anchor[1].score
            self.current_mem[anchor[0]].score = anchor_attention_decay

        return
