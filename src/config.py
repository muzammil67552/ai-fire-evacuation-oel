"""Configuration constants for the Building Fire Evacuation environment."""

RAW_MAP: list[str] = [
    "###############",
    "#2..#....#..4.#",
    "#...#.F..#....#",
    "#.............E",
    "##.####.####.##",
    "#.............#",
    "#3..#.FF.#..1.#",
    "#...#....#....#",
    "#...#....#..5.#",
    "##E##########E#",
]

WALL: str = "#"
FREE: str = "."
FIRE: str = "F"
EXIT: str = "E"

NORMAL_MOVE_COST: int = 1
DANGER_MOVE_COST: int = 3

FIRE_SPREAD_INTERVAL: int = 3

DIRECTIONS: list[tuple[str, int, int]] = [
    ("UP", -1, 0),
    ("DOWN", 1, 0),
    ("LEFT", 0, -1),
    ("RIGHT", 0, 1),
]
