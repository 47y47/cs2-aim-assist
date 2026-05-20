"""Transparent Pygame overlay for ESP visualization."""
import sys

import pygame
import numpy as np


class ESPOverlay:
    def __init__(self, screen_width=640, screen_height=640, show_fps=True, show_bbox=True):
        pygame.init()
        self.width = screen_width
        self.height = screen_height
        self.show_fps = show_fps
        self.show_bbox = show_bbox

        self.screen = pygame.display.set_mode(
            (screen_width, screen_height),
            pygame.NOFRAME | pygame.SRCALPHA,
        )

        # Make window transparent and click-through
        try:
            import ctypes
            HWND = pygame.display.get_wm_info()["window"]
            WS_EX_LAYERED = 0x80000
            WS_EX_TRANSPARENT = 0x20
            WS_EX_TOPMOST = 0x8
            style = ctypes.windll.user32.GetWindowLongW(HWND, -20)
            style |= WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST
            ctypes.windll.user32.SetWindowLongW(HWND, -20, style)
            ctypes.windll.user32.SetLayeredWindowAttributes(HWND, 0, 255, 1)
        except Exception:
            pass

        self.font = pygame.font.SysFont("consolas", 14)
        self.clock = pygame.time.Clock()
        self.running = True

        # Colors
        self.crosshair_color = (0, 255, 0)
        self.target_color = (255, 0, 0)
        self.detection_color = (255, 255, 255)

    def render(self, detections, target, fps, crosshair):
        if not self.running:
            return

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False

        self.screen.fill((0, 0, 0, 0))  # Transparent clear

        # Draw detections
        if self.show_bbox:
            for d in detections:
                color = self.target_color if d is target else self.detection_color
                x1, y1, x2, y2 = d["bbox"]
                pygame.draw.rect(self.screen, color, (x1, y1, x2 - x1, y2 - y1), 2)
                # Confidence label
                label = f"{d['class_name']} {d['confidence']:.2f}"
                text = self.font.render(label, True, color)
                self.screen.blit(text, (x1, y1 - 15))

        # Draw crosshair
        cx, cy = crosshair
        pygame.draw.circle(self.screen, self.crosshair_color, (cx, cy), 5, 1)
        pygame.draw.line(self.screen, self.crosshair_color, (cx - 10, cy), (cx + 10, cy), 1)
        pygame.draw.line(self.screen, self.crosshair_color, (cx, cy - 10), (cx, cy + 10), 1)

        # Draw FOV circle
        if target and "_distance" in target:
            pygame.draw.circle(self.screen, (100, 100, 100), (cx, cy), 300, 1)

        # FPS display
        if self.show_fps and fps > 0:
            fps_text = self.font.render(f"FPS: {fps:.0f}", True, (0, 255, 0))
            self.screen.blit(fps_text, (10, 10))

        pygame.display.update()
        self.clock.tick(60)

    def close(self):
        self.running = False
        pygame.quit()
