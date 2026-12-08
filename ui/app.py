"""Pygame live viewer (SPEC §13).

Controls:
    Space  play / pause          S  single step          R  reset (re-seed)
    Up/Dn  sim steps per frame    L  freeze/unfreeze learning
    T      toggle trails          Y  toggle rays          Tab  cycle agent
    Click  select agent           Esc / window close  quit

Run:  python -m ui.app
"""
from __future__ import annotations

import sys
import csv
from pathlib import Path
from datetime import datetime

import numpy as np
import pygame

from config import Config
from ui.simulation import Simulation
from ui.render import WorldView
from ui import panels
from ui.export import export_samples

W, H = 1280, 860
HUD = (45, 53, 62)


def main():
    cfg = Config()
    sim = Simulation(cfg)

    pygame.init()
    screen = pygame.display.set_mode((W, H), 0 if pygame.display.get_driver() == "dummy" else pygame.SCALED | pygame.RESIZABLE)
    pygame.display.set_caption("NeuroNav | Reward-modulated SNN laboratory")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("arial", 15)
    big = pygame.font.SysFont("arial", 22, bold=True)

    view = WorldView(pygame.Rect(16, 110, 700, 700), cfg)
    inspector = pygame.Rect(730, 110, 534, 620)

    selected = sim.best_agent()
    running = True
    playing = True
    steps_per_frame = 4
    show_trails = True
    show_rays = True

    samples = []
    phase = 0
    last_sample = -1
    notice = ""
    buttons = [(pygame.Rect(16+i*207, 820, 195, 32), label, key) for i,(label,key) in enumerate([
        ("Pause / play",pygame.K_SPACE), ("Relocate rewards",pygame.K_m),
        ("Toggle learning",pygame.K_l), ("Export CSV",pygame.K_e),
        ("Reset world",pygame.K_r), ("Next agent",pygame.K_TAB)])]
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                for rect, label, key in buttons:
                    if rect.collidepoint(ev.pos):
                        ev = pygame.event.Event(pygame.KEYDOWN, key=key)
                        break
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key in (pygame.K_ESCAPE,):
                    running = False
                elif ev.key == pygame.K_SPACE:
                    playing = not playing
                elif ev.key == pygame.K_s:
                    sim.step_once()
                elif ev.key == pygame.K_m:
                    sim.relocate_rewards()
                    phase += 1
                    last_sample = -1
                    notice = f"Reward relocation: phase {phase}"
                elif ev.key == pygame.K_e:
                    try:
                        path = export_samples(samples, phase, sim)
                        notice = f"Saved {path.name}"
                    except OSError as exc:
                        notice = f"Export failed: {exc}"
                elif ev.key == pygame.K_r:
                    sim.reset(reseed=cfg.seed + 1)
                    selected = sim.best_agent()
                    samples.clear()
                    phase = 0
                    last_sample = -1
                    notice = "Environment reset"
                elif ev.key == pygame.K_l:
                    sim.set_learning(not sim.learning_enabled)
                elif ev.key == pygame.K_t:
                    show_trails = not show_trails
                elif ev.key == pygame.K_y:
                    show_rays = not show_rays
                elif ev.key == pygame.K_TAB:
                    selected = (selected + 1) % cfg.n_agents
                elif ev.key == pygame.K_UP:
                    steps_per_frame = min(64, steps_per_frame + 1)
                elif ev.key == pygame.K_DOWN:
                    steps_per_frame = max(1, steps_per_frame - 1)
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                hit = view.agent_at(sim, ev.pos)
                if hit is not None:
                    selected = hit

        if playing:
            sim.advance(steps_per_frame)

        if sim.step_count != last_sample:
            r, p = sim.occupancy_fractions()
            samples.append((phase, sim.step_count, r, p, sim.mean_reward(), sim.learning_enabled))
            last_sample = sim.step_count

        screen.fill((255, 255, 255))
        screen.set_clip(view.rect)
        view.draw(screen, sim, selected, show_rays=show_rays, show_trails=show_trails)
        screen.set_clip(None)
        panels.draw_inspector(screen, font, big, sim, selected, inspector)

        r, p = sim.occupancy_fractions()
        screen.blit(big.render("NeuroNav | Neural navigation simulator", True, HUD), (16, 8))
        screen.blit(font.render(f"{'RUNNING' if playing else 'PAUSED'}  |  {clock.get_fps():.0f} FPS  |  {steps_per_frame} steps/frame", True, HUD), (880, 14))
        for i,(label,value,color) in enumerate([
            ("Reward occupancy",f"{r:.1%}",(65,112,72)),
            ("Penalty occupancy",f"{p:.1%}",(157,77,65)),
            ("Simulation step",f"{sim.step_count:,}",HUD),
            ("Experiment phase",str(phase),HUD),
            ("Plasticity","ON" if sim.learning_enabled else "OFF",HUD)]):
            x=16+i*251
            pygame.draw.line(screen,(215,219,223),(x,100),(x+240,100))
            screen.blit(font.render(label,True,HUD),(x+10,45))
            screen.blit(big.render(value,True,color),(x+10,65))
        for rect,label,key in buttons:
            pygame.draw.rect(screen,(246,247,248),rect)
            pygame.draw.rect(screen,(190,196,202),rect,1)
            screen.blit(font.render(label,True,HUD),(rect.x+10,rect.y+7))
        for i,line in enumerate([f"Mean reward EMA: {sim.mean_reward():+.3f}",
            "Green = reward | Rose = penalty | Ochre = selected",
            "M relocate / E export / T trails / Y rays / arrows speed",notice[:72]]):
            screen.blit(font.render(line,True,HUD),(740,738+i*18))
        pygame.display.flip()
        clock.tick(60)

    pygame.quit()
    sys.exit()


def _hud(screen, font, sim, playing, spf, selected, clock):
    pop_h = np.mean([a.net.homeo_h.rate_est.mean() for a in sim.agents])
    pop_o = np.mean([a.net.homeo_o.rate_est.mean() for a in sim.agents])
    lines = [
        f"step {sim.step_count:>7d}   {'PLAY' if playing else 'PAUSE'}   "
        f"{spf} steps/frame   fps {clock.get_fps():.0f}",
        f"mean reward(ema) {sim.mean_reward():+.4f}   best {sim.best_agent()}   "
        f"sel {selected}   learning {'ON' if sim.learning_enabled else 'OFF'}",
        f"pop rate  hidden {pop_h:5.1f} Hz   output {pop_o:5.1f} Hz",
        "space:play  S:step  R:reset  L:learn  T:trails  Y:rays  Tab:cycle  click:select",
    ]
    backdrop = pygame.Surface((700, 8 + 16 * len(lines)), pygame.SRCALPHA)
    backdrop.fill((0, 0, 0, 150))
    screen.blit(backdrop, (10, 10))
    for i, ln in enumerate(lines):
        screen.blit(font.render(ln, True, HUD), (16, 14 + i * 16))


if __name__ == "__main__":
    main()
