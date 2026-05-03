# ============================================================
#  visualization.py  –  Enhanced Pygame Warehouse Renderer v4
# ============================================================
"""
Visual upgrades:
  • Robot drawn as a proper wheeled robot (body + head + antenna + wheels)
  • Packages drawn as 3D boxes with a zone-colour label on top
  • Dynamic obstacles drawn as forklift/worker icons
  • Shelves drawn as rack units with shelf levels
  • Delivery zones have dock-door arrows + zone letter
  • HUD shows coloured zone badges instead of plain dots
  • Step progress bar in HUD
  • Particle bursts on pickup/drop
"""

import math
import pygame
import numpy as np
from config import *


class Renderer:
    def __init__(self, env, agent=None):
        self.env   = env
        self.agent = agent

        pygame.init()
        pygame.display.set_caption(WINDOW_TITLE)
        self.screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
        self.clock  = pygame.time.Clock()

        try:
            self.font_title = pygame.font.SysFont("segoeui",   20, bold=True)
            self.font_lg    = pygame.font.SysFont("segoeui",   17, bold=True)
            self.font_md    = pygame.font.SysFont("consolas",  13)
            self.font_sm    = pygame.font.SysFont("consolas",  11)
            self.font_icon  = pygame.font.SysFont("segoeui",   14)
        except Exception:
            self.font_title = pygame.font.Font(None, 24)
            self.font_lg    = pygame.font.Font(None, 20)
            self.font_md    = pygame.font.Font(None, 16)
            self.font_sm    = pygame.font.Font(None, 13)
            self.font_icon  = pygame.font.Font(None, 16)

        self.tick      = 0
        self.particles = []

    # ── Public API ─────────────────────────────────────────────
    def render(self):
        self.tick += 1
        self._draw_floor()
        self._draw_zones()
        self._draw_shelves()
        self._draw_packages()
        self._draw_dynamic_obs()
        self._draw_robot()
        self._draw_particles()
        self._draw_hud()
        pygame.display.flip()
        self.clock.tick(FPS)

    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                return False
        return True

    def trigger_animation(self, kind):
        cx = self.env.robot_col * CELL_SIZE + CELL_SIZE // 2
        cy = self.env.robot_row * CELL_SIZE + CELL_SIZE // 2
        color = C_PACKAGE_GLOW if kind == "pickup" else C_GOOD
        count = 28 if kind == "drop" else 20
        for _ in range(count):
            angle = np.random.uniform(0, 2 * math.pi)
            speed = np.random.uniform(2.0, 5.5)
            self.particles.append({
                "x": cx, "y": cy,
                "vx": math.cos(angle) * speed,
                "vy": math.sin(angle) * speed,
                "life": np.random.randint(18, 35),
                "color": color,
                "radius": np.random.randint(3, 7),
            })

    def quit(self):
        pygame.quit()

    # ── Helpers ────────────────────────────────────────────────
    def _cell_rect(self, row, col):
        return pygame.Rect(col * CELL_SIZE, row * CELL_SIZE, CELL_SIZE, CELL_SIZE)

    def _cx(self, col): return col * CELL_SIZE + CELL_SIZE // 2
    def _cy(self, row): return row * CELL_SIZE + CELL_SIZE // 2

    # ── Floor ──────────────────────────────────────────────────
    def _draw_floor(self):
        self.screen.fill(C_BG)
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                rect = self._cell_rect(r, c)
                # Checkerboard subtle pattern
                shade = (38, 38, 52) if (r + c) % 2 == 0 else (32, 32, 46)
                pygame.draw.rect(self.screen, shade, rect)
                pygame.draw.rect(self.screen, C_GRID, rect, 1)

    # ── Delivery Zones ─────────────────────────────────────────
    def _draw_zones(self):
        pulse = 0.5 + 0.5 * math.sin(self.tick * 0.05)
        for zone in self.env.delivery_zones:
            zc    = C_ZONE_COLORS[zone.id]
            alpha = int(130 + 40 * pulse)

            # Fill cells
            for (r, c) in zone.cells:
                surf = pygame.Surface((CELL_SIZE, CELL_SIZE), pygame.SRCALPHA)
                pygame.draw.rect(surf, (*zc, alpha),
                                 (0, 0, CELL_SIZE, CELL_SIZE), border_radius=8)
                self.screen.blit(surf, (c * CELL_SIZE, r * CELL_SIZE))

            # Dock-door chevron arrows on each cell border toward centre
            for (r, c) in zone.cells:
                x = c * CELL_SIZE + CELL_SIZE // 2
                y = r * CELL_SIZE + CELL_SIZE // 2
                # Draw small inward arrow triangles
                pygame.draw.polygon(self.screen, (255,255,255),
                    [(x-6, y+4),(x+6, y+4),(x, y-5)])

            # Big zone letter at centre
            cr, cc = zone.center
            # Badge background circle
            bx, by = self._cx(cc), self._cy(cr)
            pygame.draw.circle(self.screen, (0,0,0), (bx, by), 18)
            pygame.draw.circle(self.screen, zc, (bx, by), 16)
            lbl = self.font_lg.render(zone.label, True, (255,255,255))
            self.screen.blit(lbl, (bx - lbl.get_width()//2,
                                   by - lbl.get_height()//2))

    # ── Shelves ─────────────────────────────────────────────────
    def _draw_shelves(self):
        for (r, c) in self.env.shelves:
            x = c * CELL_SIZE
            y = r * CELL_SIZE
            W, H = CELL_SIZE, CELL_SIZE

            # Back panel (dark wood)
            pygame.draw.rect(self.screen, (55, 35, 15),
                             (x+2, y+2, W-4, H-4), border_radius=3)

            # Three shelf levels (horizontal bars)
            for i in range(3):
                sy = y + 8 + i * ((H - 16) // 3)
                pygame.draw.rect(self.screen, (130, 90, 45),
                                 (x+4, sy, W-8, 6), border_radius=2)
                # Shelf shadow underneath
                pygame.draw.rect(self.screen, (80, 55, 25),
                                 (x+4, sy+5, W-8, 2))

            # Side uprights
            pygame.draw.rect(self.screen, (100, 65, 30), (x+3, y+3, 5, H-6))
            pygame.draw.rect(self.screen, (100, 65, 30), (x+W-8, y+3, 5, H-6))

            # Border
            pygame.draw.rect(self.screen, (160, 110, 55),
                             (x+2, y+2, W-4, H-4), 2, border_radius=3)

    # ── Packages ───────────────────────────────────────────────
    def _draw_packages(self):
        pulse = 0.5 + 0.5 * math.sin(self.tick * 0.12)
        for pkg in self.env.packages:
            if pkg.delivered or pkg.carried:
                continue

            x  = pkg.col * CELL_SIZE
            y  = pkg.row * CELL_SIZE
            cx = x + CELL_SIZE // 2
            cy = y + CELL_SIZE // 2
            zc = C_ZONE_COLORS[pkg.zone_id]

            # Outer glow ring
            glow_r = int(20 + 6 * pulse)
            glow_s = pygame.Surface((CELL_SIZE, CELL_SIZE), pygame.SRCALPHA)
            pygame.draw.circle(glow_s, (*zc, 60),
                               (CELL_SIZE//2, CELL_SIZE//2), glow_r)
            self.screen.blit(glow_s, (x, y))

            # 3D box — bottom face (shadow)
            bw = 26
            pygame.draw.rect(self.screen, (80, 60, 10),
                             (cx - bw//2 + 3, cy - bw//2 + 3, bw, bw),
                             border_radius=3)

            # 3D box — main face (cardboard colour)
            pygame.draw.rect(self.screen, (210, 170, 80),
                             (cx - bw//2, cy - bw//2, bw, bw),
                             border_radius=3)

            # Top lid (lighter)
            pygame.draw.rect(self.screen, (235, 200, 110),
                             (cx - bw//2, cy - bw//2, bw, 10),
                             border_radius=2)

            # Tape cross on box
            pygame.draw.line(self.screen, (180,130,40),
                             (cx - bw//2+2, cy), (cx + bw//2-2, cy), 2)
            pygame.draw.line(self.screen, (180,130,40),
                             (cx, cy - bw//2+2), (cx, cy + bw//2-2), 2)

            # Zone colour dot badge on top-right
            pygame.draw.circle(self.screen, (30,30,30), (cx+9, cy-9), 7)
            pygame.draw.circle(self.screen, zc, (cx+9, cy-9), 6)

            # Zone letter inside badge
            lbl = self.font_sm.render(
                self.env.delivery_zones[pkg.zone_id].label, True, (255,255,255))
            self.screen.blit(lbl, (cx+9 - lbl.get_width()//2,
                                   cy-9 - lbl.get_height()//2))

    # ── Dynamic Obstacles (Forklifts) ──────────────────────────
    def _draw_dynamic_obs(self):
        warn_pulse = 0.5 + 0.5 * math.sin(self.tick * 0.2)
        for obs in self.env.dynamic_obs:
            x  = obs.col * CELL_SIZE
            y  = obs.row * CELL_SIZE
            cx = x + CELL_SIZE // 2
            cy = y + CELL_SIZE // 2

            # Danger glow
            glow_s = pygame.Surface((CELL_SIZE, CELL_SIZE), pygame.SRCALPHA)
            glow_a = int(60 + 50 * warn_pulse)
            pygame.draw.circle(glow_s, (*C_DYNAMIC_OBS, glow_a),
                               (CELL_SIZE//2, CELL_SIZE//2), 26)
            self.screen.blit(glow_s, (x, y))

            # Forklift body (orange rectangle)
            pygame.draw.rect(self.screen, (220, 80, 30),
                             (cx-14, cy-10, 28, 20), border_radius=4)

            # Forklift cabin (darker top)
            pygame.draw.rect(self.screen, (160, 50, 20),
                             (cx-8, cy-18, 16, 10), border_radius=3)

            # Forklift forks (two prongs at front)
            pygame.draw.rect(self.screen, (240,200,50), (cx+12, cy-8, 10, 3))
            pygame.draw.rect(self.screen, (240,200,50), (cx+12, cy+3, 10, 3))

            # Wheels (4 circles)
            for wx, wy in [(cx-10, cy+10),(cx+8, cy+10),
                           (cx-10, cy-12),(cx+8, cy-12)]:
                pygame.draw.circle(self.screen, (40,40,40), (wx, wy), 5)
                pygame.draw.circle(self.screen, (80,80,80), (wx, wy), 3)

            # Warning light on top (flashing)
            wl_col = (255, 220, 0) if warn_pulse > 0.5 else (180, 120, 0)
            pygame.draw.circle(self.screen, wl_col, (cx, cy-22), 4)

    # ── Robot ──────────────────────────────────────────────────
    def _draw_robot(self):
        c  = self.env.robot_col
        r  = self.env.robot_row
        cx = self._cx(c)
        cy = self._cy(r)

        carrying  = self.env.carrying is not None
        body_col  = (0, 210, 255) if not carrying else (0, 255, 180)
        glow_col  = (0, 120, 200) if not carrying else (0, 180, 120)

        # Glow halo
        glow_s = pygame.Surface((CELL_SIZE + 20, CELL_SIZE + 20), pygame.SRCALPHA)
        pygame.draw.circle(glow_s, (*glow_col, 80),
                           (CELL_SIZE//2+10, CELL_SIZE//2+10), 30)
        self.screen.blit(glow_s, (cx - CELL_SIZE//2 - 10,
                                   cy - CELL_SIZE//2 - 10))

        # Wheels (4 rounded rectangles)
        for wx, wy in [(cx-16, cy+10),(cx+10, cy+10),
                       (cx-16, cy-14),(cx+10, cy-14)]:
            pygame.draw.rect(self.screen, (30,30,50),
                             (wx, wy, 10, 8), border_radius=3)
            pygame.draw.rect(self.screen, (80,80,100),
                             (wx+2, wy+2, 6, 4), border_radius=2)

        # Main body (rounded rectangle)
        pygame.draw.rect(self.screen, body_col,
                         (cx-14, cy-12, 28, 22), border_radius=6)

        # Body panel lines
        pygame.draw.rect(self.screen, (*glow_col, 180),
                         (cx-14, cy-12, 28, 22), 2, border_radius=6)
        pygame.draw.line(self.screen, glow_col,
                         (cx-14, cy), (cx+14, cy), 1)

        # Head / sensor dome
        pygame.draw.ellipse(self.screen, body_col,
                            (cx-10, cy-22, 20, 14))
        pygame.draw.ellipse(self.screen, (*glow_col, 200),
                            (cx-10, cy-22, 20, 14), 2)

        # Eyes (two LEDs)
        eye_col = (255,255,100) if not carrying else (100,255,200)
        pygame.draw.circle(self.screen, eye_col, (cx-4, cy-17), 3)
        pygame.draw.circle(self.screen, eye_col, (cx+4, cy-17), 3)
        pygame.draw.circle(self.screen, (0,0,0), (cx-4, cy-17), 1)
        pygame.draw.circle(self.screen, (0,0,0), (cx+4, cy-17), 1)

        # Antenna
        pygame.draw.line(self.screen, body_col, (cx, cy-22), (cx, cy-30), 2)
        pulse = 0.5 + 0.5 * math.sin(self.tick * 0.25)
        ant_col = (255, int(100+155*pulse), 0)
        pygame.draw.circle(self.screen, ant_col, (cx, cy-30), 3)

        # Carried package on robot's back
        if carrying:
            pkg = self.env.carrying
            zc  = C_ZONE_COLORS[pkg.zone_id]
            px, py = cx - 9, cy + 10
            pygame.draw.rect(self.screen, (210,170,80),
                             (px, py, 18, 14), border_radius=2)
            pygame.draw.rect(self.screen, zc,
                             (px, py, 18, 5), border_radius=2)
            # Zone letter on carried package
            lbl = self.font_sm.render(
                self.env.delivery_zones[pkg.zone_id].label, True, (255,255,255))
            self.screen.blit(lbl, (px+9-lbl.get_width()//2,
                                   py+7-lbl.get_height()//2))

    # ── Particles ──────────────────────────────────────────────
    def _draw_particles(self):
        remaining = []
        for p in self.particles:
            if p["life"] > 0:
                alpha = int(255 * p["life"] / 35)
                surf  = pygame.Surface((p["radius"]*2, p["radius"]*2),
                                       pygame.SRCALPHA)
                pygame.draw.circle(surf, (*p["color"][:3], alpha),
                                   (p["radius"], p["radius"]), p["radius"])
                self.screen.blit(surf, (int(p["x"])-p["radius"],
                                        int(p["y"])-p["radius"]))
                p["x"]   += p["vx"]
                p["y"]   += p["vy"]
                p["vy"]  += 0.12
                p["life"] -= 1
                remaining.append(p)
        self.particles = remaining

    # ── HUD ────────────────────────────────────────────────────
    def _draw_hud(self):
        hud_x = GRID_COLS * CELL_SIZE

        # HUD background with subtle gradient simulation
        pygame.draw.rect(self.screen, (8, 8, 18),
                         (hud_x, 0, HUD_WIDTH, WINDOW_H))
        pygame.draw.rect(self.screen, (30, 30, 60),
                         (hud_x, 0, 3, WINDOW_H))

        y = 0

        def txt(text, font, color=C_TEXT, indent=14):
            nonlocal y
            surf = font.render(text, True, color)
            self.screen.blit(surf, (hud_x + indent, y))
            y += surf.get_height() + 5

        def sep(thick=False):
            nonlocal y
            y += 4
            col = (50, 50, 90) if not thick else (80, 80, 140)
            pygame.draw.line(self.screen, col,
                             (hud_x+8, y), (hud_x+HUD_WIDTH-8, y),
                             2 if thick else 1)
            y += 6

        def badge(label, color, x_off, y_off, w=22, h=16):
            pygame.draw.rect(self.screen, color,
                             (hud_x + x_off, y_off, w, h), border_radius=4)
            lbl = self.font_sm.render(label, True, (255,255,255))
            self.screen.blit(lbl, (hud_x+x_off+w//2-lbl.get_width()//2,
                                   y_off+h//2-lbl.get_height()//2))

        # ── Title ──────────────────────────────────────────────
        y = 10
        pygame.draw.rect(self.screen, (20, 20, 50),
                         (hud_x+4, y, HUD_WIDTH-8, 38), border_radius=6)
        txt("🤖 DELIVERY BOT", self.font_title, (0, 220, 255), indent=10)
        txt("Warehouse Navigation RL", self.font_sm, (120,140,180), indent=12)
        sep(thick=True)

        # ── Scoreboard ─────────────────────────────────────────
        # Section header with bg
        pygame.draw.rect(self.screen, (25,25,55),
                         (hud_x+4, y, HUD_WIDTH-8, 20), border_radius=4)
        txt("  SCOREBOARD", self.font_md, C_HIGHLIGHT)
        y += 2

        rew_col = C_GOOD if self.env.total_reward >= 0 else C_BAD
        txt(f"  Reward    {self.env.total_reward:>+8.1f}", self.font_md, rew_col)

        # Deliveries with filled dots
        d = self.env.deliveries
        txt(f"  Deliveries       {d:>3}", self.font_md, C_GOOD)

        col_col = C_BAD if self.env.collisions > 0 else (100,150,100)
        txt(f"  Collisions       {self.env.collisions:>3}", self.font_md, col_col)

        # Step progress bar
        steps = self.env.step_count
        max_s = MAX_STEPS_PER_EPISODE
        bar_w = HUD_WIDTH - 28
        bar_h = 8
        pygame.draw.rect(self.screen, (40,40,60),
                         (hud_x+14, y, bar_w, bar_h), border_radius=4)
        fill  = int(bar_w * steps / max_s)
        bar_col = C_GOOD if steps < max_s*0.7 else (255,180,0) if steps < max_s*0.9 else C_BAD
        if fill > 0:
            pygame.draw.rect(self.screen, bar_col,
                             (hud_x+14, y, fill, bar_h), border_radius=4)
        pygame.draw.rect(self.screen, (80,80,120),
                         (hud_x+14, y, bar_w, bar_h), 1, border_radius=4)
        y += bar_h + 3
        txt(f"  Steps {steps:>4}/{max_s}", self.font_sm, (150,150,180))
        sep()

        # ── Agent ──────────────────────────────────────────────
        if self.agent:
            info = self.agent.get_info()
            pygame.draw.rect(self.screen, (25,25,55),
                             (hud_x+4, y, HUD_WIDTH-8, 20), border_radius=4)
            txt("  AGENT", self.font_md, C_HIGHLIGHT)
            txt(f"  {info['type']}", self.font_sm, (180,200,220))
            # Epsilon bar
            eps   = info['epsilon']
            eps_w = int((HUD_WIDTH-28) * eps)
            pygame.draw.rect(self.screen, (40,40,60),
                             (hud_x+14, y, HUD_WIDTH-28, 6), border_radius=3)
            if eps_w > 0:
                pygame.draw.rect(self.screen, (180,100,220),
                                 (hud_x+14, y, eps_w, 6), border_radius=3)
            y += 9
            txt(f"  Explore (ε) {eps:.3f}", self.font_sm, (180,140,220))
            if "avg_loss" in info:
                txt(f"  Loss        {info['avg_loss']:.5f}", self.font_sm)
            if "replay" in info:
                txt(f"  Replay buf  {info['replay']}", self.font_sm)
            sep()

        # ── Packages ───────────────────────────────────────────
        pygame.draw.rect(self.screen, (25,25,55),
                         (hud_x+4, y, HUD_WIDTH-8, 20), border_radius=4)
        txt("  PACKAGES", self.font_md, C_HIGHLIGHT)
        for pkg in self.env.packages:
            zc  = C_ZONE_COLORS[pkg.zone_id]
            zlb = self.env.delivery_zones[pkg.zone_id].label
            if pkg.delivered:
                icon, status, col = "✓", "Delivered", C_GOOD
            elif pkg.carried:
                icon, status, col = "▲", f"→ Zone {zlb}", C_HIGHLIGHT
            else:
                icon, status, col = "◇", f"Zone {zlb} ({pkg.row},{pkg.col})", C_TEXT

            # Zone colour badge
            badge(zlb, zc, 14, y+1, w=18, h=15)
            surf = self.font_sm.render(f" {icon} Pkg#{pkg.id}: {status}",
                                        True, col)
            self.screen.blit(surf, (hud_x+34, y+2))
            y += 19
        sep()

        # ── Zone Legend ────────────────────────────────────────
        pygame.draw.rect(self.screen, (25,25,55),
                         (hud_x+4, y, HUD_WIDTH-8, 20), border_radius=4)
        txt("  ZONES", self.font_md, C_HIGHLIGHT)

        # Draw zones in 2x2 grid
        zone_labels = [(z.id, z.label) for z in self.env.delivery_zones]
        for i, (zid, zlbl) in enumerate(zone_labels):
            zc   = C_ZONE_COLORS[zid]
            col  = (i % 2) * (HUD_WIDTH // 2 - 10)
            row  = (i // 2) * 22
            bx   = hud_x + 14 + col
            by   = y + row
            pygame.draw.rect(self.screen, zc, (bx, by, 18, 15), border_radius=4)
            lbl  = self.font_sm.render(zlbl, True, (255,255,255))
            self.screen.blit(lbl, (bx+9-lbl.get_width()//2,
                                   by+7-lbl.get_height()//2))
            name = self.font_sm.render(f" Zone {zlbl}", True, C_TEXT)
            self.screen.blit(name, (bx+20, by+1))
        y += 48
        sep()

        # ── Last Event ─────────────────────────────────────────
        pygame.draw.rect(self.screen, (25,25,55),
                         (hud_x+4, y, HUD_WIDTH-8, 20), border_radius=4)
        txt("  LAST EVENT", self.font_md, C_HIGHLIGHT)

        ev  = self.env.last_event
        if "✅" in ev or "📦" in ev:
            ev_col = C_GOOD
            pygame.draw.rect(self.screen, (20,60,20),
                             (hud_x+4, y, HUD_WIDTH-8, 16), border_radius=3)
        elif "💥" in ev or "❌" in ev:
            ev_col = C_BAD
            pygame.draw.rect(self.screen, (60,15,15),
                             (hud_x+4, y, HUD_WIDTH-8, 16), border_radius=3)
        else:
            ev_col = (180,200,220)

        # Word wrap
        words = ev
        if len(words) > 30:
            txt(words[:30], self.font_sm, ev_col)
            txt(words[30:], self.font_sm, ev_col)
        else:
            txt(words, self.font_sm, ev_col)

        # Reward delta with colour
        if self.env.last_reward != 0:
            rc  = C_GOOD if self.env.last_reward > 0 else C_BAD
            sym = "▲" if self.env.last_reward > 0 else "▼"
            txt(f"  {sym} Δ reward: {self.env.last_reward:+.1f}",
                self.font_sm, rc)
        sep()

        # ── Footer ─────────────────────────────────────────────
        txt("  ESC to quit", self.font_sm, (70, 70, 100))