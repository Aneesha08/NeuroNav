"""World-view rendering: regions, agents, rays, trails (SPEC §13.1).

Pure drawing against a read-only Simulation.state -- no simulation logic here.
"""
from __future__ import annotations

import math

import numpy as np
import pygame

from env.regions import TYPE_REWARD, TYPE_PUNISH, TYPE_WALL, TYPE_AGENT, TYPE_NONE

BG = (255, 255, 255)
WALL = (170, 177, 184)
REWARD = (112, 153, 102)
PUNISH = (190, 124, 110)
AGENT = (75, 96, 120)
AGENT_SEL = (174, 128, 42)
TRAIL = (170, 181, 194)

RAY_COLOR = {
    TYPE_REWARD: (112, 153, 102),
    TYPE_PUNISH: (190, 124, 110),
    TYPE_WALL: (160, 166, 173),
    TYPE_AGENT: (75, 96, 120),
    TYPE_NONE: (215, 219, 224),
}


class WorldView:
    def __init__(self, rect: pygame.Rect, cfg):
        self.rect = rect
        self.cfg = cfg
        self.label_font = pygame.font.SysFont("arial", 13)
        self.scale = min(rect.width, rect.height) / max(cfg.world_w, cfg.world_h)

    def w2s(self, p):
        """World coords -> screen pixel (y flipped so +y is up)."""
        x = self.rect.x + p[0] * self.scale
        y = self.rect.y + self.rect.height - p[1] * self.scale
        return int(x), int(y)

    def agent_at(self, sim, mouse):
        """Return the index of the agent under `mouse`, or None."""
        best, best_d = None, 18
        for a in sim.agents:
            sx, sy = self.w2s(sim.world.pos[a.idx])
            d = math.hypot(sx - mouse[0], sy - mouse[1])
            if d < best_d:
                best, best_d = a.idx, d
        return best

    def draw(self, surface, sim, selected, show_rays=True, show_trails=True):
        cfg = self.cfg
        pygame.draw.rect(surface, (252, 252, 252), self.rect)
        pygame.draw.rect(surface, WALL, self.rect, 2)

        for x in range(self.rect.left, self.rect.right, 35):
            pygame.draw.line(surface, (233, 235, 237), (x, self.rect.top), (x, self.rect.bottom-1))
        for y in range(self.rect.top, self.rect.bottom, 35):
            pygame.draw.line(surface, (233, 235, 237), (self.rect.left, y), (self.rect.right-1, y))

        # regions as translucent fills
        overlay = pygame.Surface((self.rect.width, self.rect.height), pygame.SRCALPHA)
        for reg in sim.world.regions:
            color = REWARD if reg.sign > 0 else PUNISH
            alpha = int(35 + 55 * min(1.0, reg.magnitude))
            cx = reg.cx * self.scale
            cy = self.rect.height - reg.cy * self.scale
            pygame.draw.circle(overlay, (*color, alpha), (int(cx), int(cy)),
                               int(reg.r * self.scale))
            pygame.draw.circle(overlay, (*color, 200), (int(cx), int(cy)),
                               int(reg.r * self.scale), 2)
        surface.blit(overlay, self.rect.topleft)
        counts = {True: 0, False: 0}
        for reg in sim.world.regions:
            positive = reg.sign > 0
            counts[positive] += 1
            label = self.label_font.render(("R" if positive else "P") + str(counts[positive]), True, (65, 78, 65) if positive else (120, 65, 55))
            surface.blit(label, label.get_rect(center=self.w2s((reg.cx, reg.cy))))

        # trails
        if show_trails:
            for a in sim.agents:
                if len(a.trail) > 1:
                    pts = [self.w2s(p) for p in a.trail]
                    pygame.draw.lines(surface, TRAIL, False, pts, 1)

        # rays from the selected agent
        if show_rays and selected is not None:
            origin = self.w2s(sim.world.pos[selected])
            for ray in range(cfg.n_rays):
                hp = sim.hit_point[selected, ray]
                t = int(sim.hit_type[selected, ray])
                pygame.draw.line(surface, RAY_COLOR[t], origin, self.w2s(hp), 1)

        # agents as oriented triangles, tinted by recent reward
        for a in sim.agents:
            self._draw_agent(surface, sim, a, selected)

    def _draw_agent(self, surface, sim, a, selected):
        pos = sim.world.pos[a.idx]
        heading = sim.world.heading[a.idx]
        size = max(6, self.cfg.agent_radius * self.scale * 1.6)
        cx, cy = self.w2s(pos)
        # triangle points: nose + two tails (screen y is flipped, so negate angle)
        ang = -heading
        nose = (cx + size * math.cos(ang), cy + size * math.sin(ang))
        left = (cx + size * math.cos(ang + 2.5), cy + size * math.sin(ang + 2.5))
        right = (cx + size * math.cos(ang - 2.5), cy + size * math.sin(ang - 2.5))

        if a.idx == selected:
            color = AGENT_SEL
        else:
            # green when doing well, red when doing badly
            r = np.clip(a.reward_ema * 6, -1, 1)
            color = (int(85 - 30 * r), int(100 + 30 * r), 120)
        pygame.draw.polygon(surface, color, [nose, left, right])
        if a.idx == selected:
            pygame.draw.polygon(surface, (65, 52, 28), [nose, left, right], 2)
