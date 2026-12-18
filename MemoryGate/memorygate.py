import time, math, orjson, math
import numpy as np
from typing import Literal, Any
from contextlib import contextmanager
from collections.abc import Generator
from MemoryGate.oai_template import ChatCompletion
from dataclasses import dataclass, field

@dataclass(slots=True)
class Coordinates():
    x: int
    y: int

@dataclass(slots=True)
class DecayedAttention():
    attention_focus: np.ndarray
    decay_rate: Literal[5,15]

@dataclass(slots=True)
class DictSpace():
    """Represents attention and scoring metrics mapped to coordinate points.

    Attributes:
        context_importance: Singular coordinate, or multiple coordinates under one x/y point.
        context_relevance: Singular coordinate, or multiple coordinates under one x/y point.
        attention: The string message as attention anchor, singular or multiple under one x/y point.
        score: Relevance score computation, singular or multiple  under one x/y point

    Examples:
        Single coordinate entry:

        >>> space_single = {
        ...     "1,2": DictSpace(
        ...         context_importance=1,
        ...         context_relevance=2,
        ...         attention="Test",
        ...         score=100,
        ...     )
        ... }

        Grouped coordinates under a single point:

        >>> space_grouped = {
        ...     "1": DictSpace(
        ...         context_importance=1,
        ...         context_relevance=[2, 3, 4],
        ...         attention=["Attention 1", "Attention 2", "Attention 3"],
        ...         score=[100, 95, 80],
        ...     )
        ... }
    """

    context_importance: int | list[int]
    context_relevance: int | list[int] 
    attention: str
    score: int

@dataclass(slots=True)
class CurrentMemorySpace():
    current_memory_space: dict[str, DictSpace] = field(default_factory=dict)

@dataclass(slots=True)
class CurrentMemoryAnchor():
    current_memory_space_anchor: DictSpace

@contextmanager
def attention_adder(
    memory_dict: dict[str, DictSpace], 
    memory_space: np.ndarray, 
    coordinates: Coordinates | list[float], 
    attention: str
    ) -> Generator[Coordinates | dict | None, None, None]:

    if (len(memory_dict.items()) > 1000):
        yield memory_space

    x = coordinates.x if isinstance(coordinates, Coordinates) else coordinates[0] if isinstance(coordinates, list) else None
    y = coordinates.y if isinstance(coordinates, Coordinates) else coordinates[1] if isinstance(coordinates, list) else None

    if (x is None and y is None):
        yield None
    elif (x is None or y is None):
        x = 0 if x is None else x
        y = 0 if y is None else y

    x_row = int(x)
    y_col = int(y)

    yield Coordinates(x=x_row, y=y_col)

    if (x > 1000 or y > 1000 & len(memory_dict.items()) < 1000):

        last_coordinates = list(memory_dict.keys())[-1]
        last_memory_index: int = 0

        if (last_coordinates[0]) == "-":
            last_memory_index = int(last_coordinates[1])
        else:
            last_memory_index = int(list(memory_dict.keys())[-1][0])

        x_row = last_memory_index + 1

    memory_space['context importance'][x_row] = x_row
    memory_space['context relevance'][x_row] = y_col
    memory_space['score'][x_row] = 100
    memory_space['attention'][x_row] = attention

dt = np.dtype([('context importance', 'i4'), ('context relevance', 'i4'), ('score', 'f8'), ('attention', 'U10')])

class Space:
    working_memory: dict[str, DictSpace]
    memory_space: np.ndarray
    decay: DecayedAttention

    __slots__ = ['working_memory', 'memory_space', 'decay']

    def __init__(self):
        self.working_memory: dict[str, DictSpace] = {}
        self.memory_space = np.zeros((1000, 4), dtype=dt)
        self.decay = DecayedAttention(attention_focus=None, decay_rate=5)

    def compute_attention(self, coordinates: Coordinates) -> Coordinates:

        if (len(self.working_memory.items()) == 0 or (coordinates.x == 0 and coordinates.y == 0)):
            return coordinates
        elif (coordinates.x == 0 and coordinates.y == 0):
            return coordinates

        # We compute based on their X - context importance, and Y - context relevance, 
        # so we assume context importance has a relationship with context relevance
        
        dot = np.dot([coordinates.x, coordinates.y], [self.memory_space[0,0]['context importance'], self.memory_space[0,0]['context relevance']])
        
        magnitude_importance = math.sqrt((coordinates.x ** 2) + (coordinates.y ** 2))
        magnitude_relevance = math.sqrt((self.memory_space[0,0]['context importance'] ** 2) + (self.memory_space[0,0]['context relevance'] ** 2))
        
        similarity = dot / (magnitude_importance * magnitude_relevance)

        distance = ((coordinates.x - self.memory_space[0][0]['context importance'])) + ((coordinates.y - self.memory_space[0,0]['context relevance']))
        attention_equation = similarity * distance

        if (attention_equation == 0 or attention_equation == 1 or np.isnan(attention_equation)):
            
            return coordinates

        elif (attention_equation > 1):

            return Coordinates(
                x=coordinates.x - self.memory_space[0,0]['context importance'],
                y=coordinates.y - self.memory_space[0,0]['context relevance']
                )

        elif (attention_equation < 1):
            
            return Coordinates(
                x=coordinates.x - self.memory_space[0,0]['context importance'] - distance,
                y=coordinates.y - self.memory_space[0,0]['context relevance'] - distance
            )

    def add_memory(self, attention: str, coordinates: Coordinates) -> None | bool:
        xy: Coordinates = self.compute_attention(coordinates)

        with attention_adder(
            memory_dict=self.working_memory, 
            memory_space=self.memory_space, 
            coordinates=xy, 
            attention=attention
        ) as coordinates:

            current_space = self.memory_space
            current_memory = self.working_memory

            if (len(current_memory["context importance"][coordinates.x]) != dict):

                # We extract the xy that had this spot first before expanding to dictionary
                # and inserting new y coordinates under the same x coordinates
                before_dict_x = current_space["context importance"][coordinates.x]
                before_dict_y = current_space["context importance"][coordinates.x]

                current_space["context importance"][before_dict_x] = {f"{before_dict_y}": current_space["context importance"][before_dict_x]}
                current_space["context relevance"][before_dict_x] = {f"{before_dict_y}": current_space["context relevance"][before_dict_x]}
                current_space["score"][before_dict_x] = {f"{before_dict_y}": current_space["score"][before_dict_x]}
                current_space["attention"][before_dict_x] = {f"{before_dict_y}": current_space["attention"][before_dict_x]}

            if (len(current_space)[coordinates.x] != 0 and coordinates.x):

                current_space["context importance"][coordinates.x] = {f"{coordinates.y}": current_space["context importance"][coordinates.x]}
                current_space["context relevance"][coordinates.x] = {f"{coordinates.y}": current_space["context relevance"][coordinates.x]}
                current_space["score"][coordinates.x] = {f"{coordinates.y}": current_space["score"][coordinates.x]}
                current_space["attention"][coordinates.x] = {f"{coordinates.y}": current_space["attention"][coordinates.x]}

            self.memory_space = current_space

        if (f"{xy.x},{xy.y}" not in self.working_memory.keys()):

            self.working_memory[f"{xy.x},{xy.y}"] = DictSpace(
                context_importance=xy.x,
                context_relevance=xy.y,
                attention=attention,
                score=100
            )

        self.working_memory[f"{xy.x},{xy.y}"].attention = attention

    def decay_current(self, decayed_attention_score: float) -> None:

        self.memory_space['score'][0] = decayed_attention_score
        self.working_memory[list(self.working_memory.keys())[0]].score = decayed_attention_score

        return

    def new_short_term_memory(self, attention) -> None:

        # check if any attention embeddings are at most 5 coordinates away, we could keep them.
        # 5 - not too relevant, still a little bit of context and relevance

        match = (self.memory_space[0,0]['context importance'] > self.memory_space['context importance']) & (self.memory_space[0,0]['context relevance'] > self.memory_space['context relevance'])

        matching_mems_embeds = np.where(match)[0]
        new_memory_space = np.zeros((1000, 4), dtype=dt)

        new_memory_space[matching_mems_embeds] = self.memory_space[matching_mems_embeds]

        self.memory_space = new_memory_space

        self.memory_space = attention_adder(
            memory_dict=self.working_memory,
            memory_space=self.memory_space, 
            coordinates=[0,0], 
            attention=attention
        )
        
        self.working_memory.clear()

    def get_current_attention(self) -> DecayedAttention | None:

        """Returns the current attention anchor and its decay rate.

        The decay rate is higher (15.0) if working memory exceeds 4 items,
        otherwise it defaults to 5.0.
        """

        if (len(self.working_memory.items()) == 0):
           return None
        
        self.decay.attention_focus= self.memory_space[0]

        if len(self.working_memory.items()) > 4:
            self.decay.decay_rate = 15.0
            return self.decay
            
        return self.decay

    def get_memory_space_dict(self) -> dict[str, DictSpace]:
        
        return self.working_memory

    def get_memory_space(self) -> np.ndarray:

        return self.memory_space

class Gate:

    attention: Space
    attention_count: int
    dict_memory: dict[str, DictSpace]
    schema: dict[str, any]
    time: float

    __slots__ = ['attention', 'dict_memory', 'attention_count', 'time', 'schema']
     
    def __init__(self):
        
        self.attention = Space()
        self.dict_memory: dict[str, DictSpace] = {}
        self.attention_count = 0
        self.time = 0.0
        self.schema = {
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

    def attach(self, deep_memory: bool = False) -> None | Literal[False] | CurrentMemoryAnchor | CurrentMemorySpace:

        self.time: float = time.time()

        if (len(self.dict_memory.items()) == 0):
            # If none, gate object should skip adding it to the API schema.
            return None

        if (deep_memory):
            return CurrentMemorySpace(current_memory_space = self.dict_memory)

        # Return the first row in the 2D array via dictionary,
        # first row is the attention anchor for the current session

        return CurrentMemoryAnchor(current_memory_space_anchor = list(self.dict_memory.items())[0])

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
        
        self.push_attention(new_attention["attention"], xy)

    def push_attention(self, attention: str, xy: Coordinates) -> None | bool:

        '''
            Pushing to the attention space is what makes the LLM agent remember what to remember on,
            and rely on for context during roleplays.
        '''

        if not isinstance(xy, Coordinates):
            print(f"{xy} is not a Coordinate object.")
            return False

        current_anchor: DecayedAttention | None = self.attention.get_current_attention()

        if (current_anchor == None):
            self.attention.add_memory(attention, xy)
            return

        decay = False

        if (current_anchor.attention_focus['score'][0] > 40):
            decay = True

        current_attention_decay: float | None = self.decay_compute(current_anchor.attention_focus['score'][0], self.time, current_anchor.decay_rate) if decay else None

        if (not isinstance(current_attention_decay, float)):
            self.attention.add_memory(attention, xy)
            return

        self.attention.decay_current(current_attention_decay)
        self.attention.add_memory(attention, xy)

        if (f"{xy.x},{xy.y}" not in self.dict_memory.keys()):

            self.dict_memory[f"{xy.x},{xy.y}"] = DictSpace(
                context_importance=xy.x,
                context_relevance=xy.y,
                attention=attention,
                score=100.0
            )

        self.dict_memory[f"{xy.x},{xy.y}"].context_importance = xy.x
        self.dict_memory[f"{xy.x},{xy.y}"].context_relevance = xy.y
        self.dict_memory[f"{xy.x},{xy.y}"].attention = attention
        self.attention_count += 1

        return

    def decay_compute(self, current_attention_decay: float, last_timestamp: float, decay_rate: Literal[5, 15]) -> Any | float:
            """
            Applies exponential decay to the working memory based on elapsed time.
            """
            current_time = time.time()
            time_delta_seconds = current_time - last_timestamp
            decay_factor = 0
    
            if (time_delta_seconds < current_time):
                print("Elapsed time does not warrant exponential decay yet.") 
                return False
            elif (time_delta_seconds > current_time): 
                decay_factor = np.exp(-decay_rate * time_delta_seconds)
    
            decayed_current_attention = current_attention_decay * decay_factor
            
            return decayed_current_attention