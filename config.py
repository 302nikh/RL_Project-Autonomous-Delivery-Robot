# ============================================================
#  config.py  –  Central Configuration for Autonomous Delivery Robot
# ============================================================

# ──────────────────────────────────────────────
#  GRID / ENVIRONMENT
# ──────────────────────────────────────────────
GRID_ROWS      = 12
GRID_COLS      = 16
CELL_SIZE      = 60
FPS            = 30

# ──────────────────────────────────────────────
#  WAREHOUSE LAYOUT
# ──────────────────────────────────────────────
NUM_SHELVES        = 12
NUM_DELIVERY_ZONES = 4
NUM_PACKAGES       = 3
NUM_DYNAMIC_OBS    = 2    # reduced from 4 → easier early learning

# ──────────────────────────────────────────────
#  ACTIONS
# ──────────────────────────────────────────────
ACTION_NAMES = {
    0: "UP",
    1: "DOWN",
    2: "LEFT",
    3: "RIGHT",
    4: "PICKUP",
    5: "DROP",
}
NUM_ACTIONS = len(ACTION_NAMES)

# ──────────────────────────────────────────────
#  STATE SPACE
# ──────────────────────────────────────────────
STATE_SIZE = 12

# ──────────────────────────────────────────────
#  REWARDS
# ──────────────────────────────────────────────
REWARD_DELIVERY        =  20.0
REWARD_PICKUP          =   5.0
REWARD_STEP            =  -0.3   # reduced penalty → less pressure, more exploration
REWARD_COLLISION       =  -5.0   # reduced from -10 → softer early signal
REWARD_WRONG_DROP      = -10.0
REWARD_IDLE_PICKUP     =  -1.0   # reduced from -2
REWARD_EFFICIENT_BONUS =   5.0

EFFICIENCY_THRESHOLD   = 80

# ──────────────────────────────────────────────
#  Q-LEARNING HYPER-PARAMS
# ──────────────────────────────────────────────
QL_ALPHA          = 0.15     # slightly higher LR for faster tabular learning
QL_GAMMA          = 0.95
QL_EPSILON_START  = 1.0
QL_EPSILON_MIN    = 0.05
QL_EPSILON_DECAY  = 0.997    # slower decay → more exploration early

# ──────────────────────────────────────────────
#  DQN HYPER-PARAMS
# ──────────────────────────────────────────────
DQN_HIDDEN_LAYERS     = [256, 256]   # larger network
DQN_LR                = 5e-4         # lower LR for stability
DQN_GAMMA             = 0.95
DQN_EPSILON_START     = 1.0
DQN_EPSILON_MIN       = 0.05
DQN_EPSILON_DECAY     = 0.998        # slow decay → long exploration
DQN_BATCH_SIZE        = 128
DQN_REPLAY_BUFFER     = 30_000
DQN_TARGET_UPDATE     = 300
DQN_MIN_REPLAY        = 1000         # start learning after 1000 transitions
DQN_TAU               = 0.005

# ──────────────────────────────────────────────
#  TRAINING
# ──────────────────────────────────────────────
TRAIN_EPISODES        = 3000
MAX_STEPS_PER_EPISODE = 300
EVAL_INTERVAL         = 100
EVAL_EPISODES         = 10
SAVE_INTERVAL         = 500
LOG_DIR               = "logs"
MODEL_DIR             = "models"
RESULTS_DIR           = "results"

# ──────────────────────────────────────────────
#  COLOURS  (R,G,B)
# ──────────────────────────────────────────────
C_BG            = (20,  20,  30)
C_GRID          = (40,  40,  55)
C_FLOOR         = (35,  35,  50)
C_SHELF         = (80,  55,  30)
C_SHELF_FACE    = (110, 80,  40)
C_ROBOT         = (0,  180, 255)
C_ROBOT_CARRY   = (0,  255, 180)
C_ROBOT_GLOW    = (0,  100, 160)
C_PACKAGE       = (255, 230, 50)
C_PACKAGE_GLOW  = (255, 180, 0)
C_DYNAMIC_OBS   = (220, 60,  60)
C_DYNAMIC_GLOW  = (150, 30,  30)
C_ZONE_COLORS   = [
    (60, 200,  90),
    (60, 130, 220),
    (220, 160, 40),
    (200,  60, 200),
]
C_ZONE_ALPHA    = 160
C_HUD_BG        = (10,  10,  18)
C_TEXT          = (230, 230, 240)
C_HIGHLIGHT     = (255, 220,  60)
C_GOOD          = (80,  230, 120)
C_BAD           = (230,  80,  80)

# ──────────────────────────────────────────────
#  WINDOW
# ──────────────────────────────────────────────
HUD_WIDTH       = 300
WINDOW_W        = GRID_COLS * CELL_SIZE + HUD_WIDTH
WINDOW_H        = GRID_ROWS * CELL_SIZE
WINDOW_TITLE    = "Autonomous Delivery Robot — Warehouse Navigation"

# ──────────────────────────────────────────────
#  MISC
# ──────────────────────────────────────────────
SEED            = 42
RENDER_DELAY    = 0
ANIMATION_TICKS = 8
