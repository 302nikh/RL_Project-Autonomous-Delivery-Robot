# ============================================================
#  environment.py  –  Warehouse Grid Environment  (v3 - shaped rewards)
# ============================================================
import random
import numpy as np
from config import *


class Package:
    _id_counter = 0
    def __init__(self, row, col, zone_id):
        Package._id_counter += 1
        self.id        = Package._id_counter
        self.row       = row
        self.col       = col
        self.zone_id   = zone_id
        self.carried   = False
        self.delivered = False


class DeliveryZone:
    def __init__(self, zone_id, cells):
        self.id    = zone_id
        self.label = chr(ord('A') + zone_id)
        self.cells = cells

    @property
    def center(self):
        rows = [c[0] for c in self.cells]
        cols = [c[1] for c in self.cells]
        return (int(np.mean(rows)), int(np.mean(cols)))


class DynamicObstacle:
    def __init__(self, row, col):
        self.row           = row
        self.col           = col
        self.direction     = random.choice([(0,1),(0,-1),(1,0),(-1,0)])
        self.move_counter  = 0
        self.move_interval = random.randint(4, 8)


class GridWarehouse:
    """Actions: 0=UP  1=DOWN  2=LEFT  3=RIGHT  4=PICKUP  5=DROP"""

    def __init__(self, seed=SEED):
        self.rng     = random.Random(seed)
        self.np_rng  = np.random.default_rng(seed)
        self._build_static_layout()
        self.reset()

    def _build_static_layout(self):
        self.shelves = set()

        # Four shelf islands — wide aisles between them
        for r in range(2, 4):
            for c in range(2, 5):
                self.shelves.add((r, c))
        for r in range(2, 4):
            for c in range(9, 12):
                self.shelves.add((r, c))
        for r in range(8, 10):
            for c in range(2, 5):
                self.shelves.add((r, c))
        for r in range(8, 10):
            for c in range(9, 12):
                self.shelves.add((r, c))

        # Small centre obstacles
        for pos in [(5,5),(5,7),(5,9),(6,6),(6,8)]:
            self.shelves.add(pos)

        # Delivery zones (2x2 corners)
        self.delivery_zones = [
            DeliveryZone(0, [(0,0),(0,1),(1,0),(1,1)]),
            DeliveryZone(1, [(0,14),(0,15),(1,14),(1,15)]),
            DeliveryZone(2, [(10,0),(10,1),(11,0),(11,1)]),
            DeliveryZone(3, [(10,14),(10,15),(11,14),(11,15)]),
        ]
        self._zone_cells = {}
        for z in self.delivery_zones:
            for cell in z.cells:
                self._zone_cells[cell] = z.id

        for cell in self._zone_cells:
            self.shelves.discard(cell)

        self._all_cells  = {(r,c) for r in range(GRID_ROWS) for c in range(GRID_COLS)}
        self._free_cells = self._all_cells - self.shelves

    def _free_non_zone(self):
        zone_cells = set(self._zone_cells.keys())
        return list(self._free_cells - zone_cells)

    def reset(self):
        free  = self._free_non_zone()
        start = self.rng.choice(free)
        self.robot_row, self.robot_col = start
        self.carrying   = None
        self.step_count = 0

        occupied = {start}
        self.packages = []
        for _ in range(NUM_PACKAGES):
            while True:
                pos = self.rng.choice(free)
                if pos not in occupied:
                    break
            occupied.add(pos)
            zone_id = self.rng.randint(0, NUM_DELIVERY_ZONES - 1)
            self.packages.append(Package(pos[0], pos[1], zone_id))

        self.dynamic_obs = []
        for _ in range(NUM_DYNAMIC_OBS):
            while True:
                pos = self.rng.choice(free)
                if pos not in occupied:
                    break
            occupied.add(pos)
            self.dynamic_obs.append(DynamicObstacle(pos[0], pos[1]))

        self.total_reward = 0.0
        self.deliveries   = 0
        self.collisions   = 0
        self.last_reward  = 0.0
        self.last_event   = ""
        self.anim_event   = None

        # For shaping: track previous distance to target
        self._prev_dist_to_target = self._dist_to_target()
        return self._get_state()

    def _dist_to_target(self):
        """Manhattan distance to current goal (package or delivery zone)."""
        if self.carrying:
            zone = self.delivery_zones[self.carrying.zone_id]
            zr, zc = zone.center
            return abs(self.robot_row - zr) + abs(self.robot_col - zc)
        else:
            uncarried = [p for p in self.packages if not p.delivered and not p.carried]
            if uncarried:
                nearest = min(uncarried,
                              key=lambda p: abs(p.row-self.robot_row)+abs(p.col-self.robot_col))
                return abs(self.robot_row - nearest.row) + abs(self.robot_col - nearest.col)
        return 0

    def _get_state(self):
        R, C = GRID_ROWS - 1, GRID_COLS - 1

        if self.carrying:
            zone = self.delivery_zones[self.carrying.zone_id]
            zr, zc = zone.center
            pkg_r, pkg_c = zr / R, zc / C
        else:
            uncarried = [p for p in self.packages if not p.delivered and not p.carried]
            if uncarried:
                nearest = min(uncarried,
                              key=lambda p: abs(p.row-self.robot_row)+abs(p.col-self.robot_col))
                pkg_r, pkg_c = nearest.row / R, nearest.col / C
            else:
                pkg_r, pkg_c = self.robot_row / R, self.robot_col / C

        def blocked(dr, dc):
            nr, nc = self.robot_row + dr, self.robot_col + dc
            if not (0 <= nr < GRID_ROWS and 0 <= nc < GRID_COLS):
                return 1.0
            if (nr, nc) in self.shelves:
                return 1.0
            for obs in self.dynamic_obs:
                if obs.row == nr and obs.col == nc:
                    return 1.0
            return 0.0

        return np.array([
            self.robot_row / R,
            self.robot_col / C,
            1.0 if self.carrying else 0.0,
            pkg_r, pkg_c,
            pkg_r, pkg_c,
            blocked(-1, 0),
            blocked( 1, 0),
            blocked( 0, 1),
            blocked( 0,-1),
            1.0 - self.step_count / MAX_STEPS_PER_EPISODE,
        ], dtype=np.float32)

    def _move_dynamic_obs(self):
        for obs in self.dynamic_obs:
            obs.move_counter += 1
            if obs.move_counter < obs.move_interval:
                continue
            obs.move_counter = 0
            dr, dc = obs.direction
            nr, nc = obs.row + dr, obs.col + dc
            if not (0 <= nr < GRID_ROWS and 0 <= nc < GRID_COLS) or (nr, nc) in self.shelves:
                obs.direction = self.rng.choice([(0,1),(0,-1),(1,0),(-1,0)])
            else:
                obs.row, obs.col = nr, nc

    def step(self, action):
        assert action in range(NUM_ACTIONS)
        reward = REWARD_STEP
        done   = False
        self.step_count += 1
        self.anim_event = None

        prev_dist = self._prev_dist_to_target

        # ── Movement ──────────────────────────────────────────
        if action in (0, 1, 2, 3):
            dr = {0:-1, 1:1,  2:0, 3:0}[action]
            dc = {0: 0, 1:0,  2:-1, 3:1}[action]
            nr, nc = self.robot_row + dr, self.robot_col + dc

            hit_wall  = not (0 <= nr < GRID_ROWS and 0 <= nc < GRID_COLS)
            hit_shelf = (nr, nc) in self.shelves
            hit_obs   = any(o.row == nr and o.col == nc for o in self.dynamic_obs)

            if hit_wall or hit_shelf or hit_obs:
                reward += REWARD_COLLISION
                self.collisions += 1
                self.last_event = "💥 Collision!"
            else:
                self.robot_row, self.robot_col = nr, nc
                self.last_event = f"→ {ACTION_NAMES[action]}"

                # SHAPING: reward getting closer, penalise moving away
                new_dist = self._dist_to_target()
                if new_dist < prev_dist:
                    reward += 0.5      # ← key learning signal every step
                elif new_dist > prev_dist:
                    reward -= 0.2
                self._prev_dist_to_target = new_dist

        # ── Pickup ────────────────────────────────────────────
        elif action == 4:
            if self.carrying is None:
                picked = None
                for p in self.packages:
                    if not p.delivered and not p.carried:
                        if p.row == self.robot_row and p.col == self.robot_col:
                            picked = p
                            break
                if picked:
                    picked.carried  = True
                    self.carrying   = picked
                    reward         += REWARD_PICKUP
                    self.anim_event = ("pickup", ANIMATION_TICKS)
                    self.last_event = f"📦 Picked up pkg#{picked.id} → Zone {self.delivery_zones[picked.zone_id].label}"
                    self._prev_dist_to_target = self._dist_to_target()
                else:
                    reward += REWARD_IDLE_PICKUP
                    self.last_event = "⚠ No package here"
            else:
                reward += REWARD_IDLE_PICKUP
                self.last_event = "⚠ Already carrying"

        # ── Drop ──────────────────────────────────────────────
        elif action == 5:
            if self.carrying is not None:
                cell = (self.robot_row, self.robot_col)
                if cell in self._zone_cells:
                    zone_id = self._zone_cells[cell]
                    if zone_id == self.carrying.zone_id:
                        bonus   = REWARD_EFFICIENT_BONUS if self.step_count < EFFICIENCY_THRESHOLD else 0
                        reward += REWARD_DELIVERY + bonus
                        self.carrying.delivered = True
                        self.carrying.carried   = False
                        pkg           = self.carrying
                        self.carrying = None
                        self.deliveries += 1
                        self.anim_event = ("drop", ANIMATION_TICKS)
                        self.last_event = f"✅ Delivered pkg#{pkg.id} to Zone {self.delivery_zones[zone_id].label}!" + (" +BONUS" if bonus else "")
                        self._spawn_package()
                        self._prev_dist_to_target = self._dist_to_target()
                        if not [p for p in self.packages if not p.delivered]:
                            done = True
                    else:
                        reward += REWARD_WRONG_DROP
                        self.last_event = f"❌ Wrong zone (need {self.delivery_zones[self.carrying.zone_id].label})"
                else:
                    reward += REWARD_WRONG_DROP
                    self.last_event = "❌ Not a delivery zone"
            else:
                reward += REWARD_IDLE_PICKUP
                self.last_event = "⚠ Carrying nothing"

        self._move_dynamic_obs()

        if self.step_count >= MAX_STEPS_PER_EPISODE:
            done = True

        self.last_reward  = reward
        self.total_reward += reward
        return self._get_state(), reward, done, {
            "deliveries": self.deliveries,
            "collisions": self.collisions,
            "steps":      self.step_count,
        }

    def _spawn_package(self):
        free = [c for c in self._free_non_zone()
                if c != (self.robot_row, self.robot_col)
                and not any(p.row==c[0] and p.col==c[1] and not p.delivered
                            for p in self.packages)]
        if not free:
            return
        pos     = self.rng.choice(free)
        zone_id = self.rng.randint(0, NUM_DELIVERY_ZONES - 1)
        pkg     = Package(pos[0], pos[1], zone_id)
        for i, p in enumerate(self.packages):
            if p.delivered:
                self.packages[i] = pkg
                return
        self.packages.append(pkg)

    def get_active_packages(self):
        return [p for p in self.packages if not p.delivered]

    def get_state_size(self):  return STATE_SIZE
    def get_num_actions(self): return NUM_ACTIONS