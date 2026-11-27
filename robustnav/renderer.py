"""Pygame UI is optional: nothing in the simulator imports pygame."""
import math
from pathlib import Path
from .sensors import measure, MAX_DISTANCE

PIXELS_PER_METER = 90
MARGIN = 26
HUD_W = 260


def run_window(world, simulation, expert, path, seed: int = 31,
               screenshot_dir: str = "reports/phase1/screenshots", window_scale: float = 1.0):
    import pygame
    pygame.init()
    map_w = round(world.width * PIXELS_PER_METER)
    map_h = round(world.height * PIXELS_PER_METER)
    win_w = map_w + HUD_W + MARGIN * 3
    win_h = map_h + MARGIN * 2
    if not 0.5 <= window_scale <= 1.5:
        raise ValueError("window_scale must be between 0.5 and 1.5")
    screen_size = (round(win_w * window_scale), round(win_h * window_scale))
    screen = pygame.display.set_mode(screen_size)
    # Draw at the original resolution, then scale the complete interface.
    # World coordinates and simulation physics are unchanged.
    display = pygame.Surface((win_w, win_h))
    pygame.display.set_caption("RobustNav | Phase 1: Expert Navigation")
    font = pygame.font.SysFont("consolas", 18)
    title_font = pygame.font.SysFont("segoeui", 29, bold=True)
    clock = pygame.time.Clock()
    running, paused, show_rays, accumulator = True, False, True, 0.0

    def world_pos(x, y):
        return round(MARGIN + x * PIXELS_PER_METER), round(MARGIN + y * PIXELS_PER_METER)

    def draw_label(label, x, y, color=(187, 204, 220)):
        display.blit(font.render(label, True, color), (x, y))

    while running:
        frame_dt = min(clock.tick(60) / 1000.0, 0.1)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_v:
                    show_rays = not show_rays
                elif event.key == pygame.K_p:
                    directory = Path(screenshot_dir)
                    directory.mkdir(parents=True, exist_ok=True)
                    filename = directory / f"{world.name}_seed{seed}_{simulation.status}_step{simulation.steps:04d}.png"
                    pygame.image.save(display, str(filename))
                    print(f"Screenshot saved: {filename}")
        if not paused and simulation.status == "running":
            accumulator += frame_dt
            while accumulator >= simulation.dt and simulation.status == "running":
                simulation.step(expert.act(simulation.robot))
                accumulator -= simulation.dt

        display.fill((12, 21, 37))
        pygame.draw.rect(display, (22, 35, 53), pygame.Rect(MARGIN, MARGIN, map_w, map_h), border_radius=4)
        pygame.draw.rect(display, (89, 113, 137), pygame.Rect(MARGIN, MARGIN, map_w, map_h), 2, border_radius=4)
        for obstacle in world.obstacles:
            a = world_pos(obstacle.x, obstacle.y)
            pygame.draw.rect(display, (88, 107, 126), pygame.Rect(*a, round(obstacle.w * PIXELS_PER_METER), round(obstacle.h * PIXELS_PER_METER)), border_radius=4)
        if len(path) > 1:
            pygame.draw.lines(display, (63, 147, 238), False, [world_pos(*p) for p in path], 3)
            for p in path[1:-1]:
                pygame.draw.circle(display, (107, 180, 249), world_pos(*p), 5)
        if len(simulation.trail) > 1:
            pygame.draw.lines(display, (251, 191, 86), False, [world_pos(*p) for p in simulation.trail], 2)
        pygame.draw.circle(display, (51, 211, 166), world_pos(*world.goal), 15, 3)
        pygame.draw.circle(display, (139, 170, 192), world_pos(*world.start), 8, 2)
        robot = simulation.robot
        if show_rays:
            distances = measure(world, robot)
            for i, distance in enumerate(distances):
                angle = robot.theta + i * math.tau / 12
                end = (robot.x + distance * math.cos(angle), robot.y + distance * math.sin(angle))
                pygame.draw.line(display, (58, 116, 125), world_pos(robot.x, robot.y), world_pos(*end), 1)
                if distance < MAX_DISTANCE:
                    pygame.draw.circle(display, (105, 213, 213), world_pos(*end), 3)
        pygame.draw.circle(display, (114, 179, 255), world_pos(robot.x, robot.y), round(world.robot_radius * PIXELS_PER_METER))
        nose = (robot.x + world.robot_radius * 1.25 * math.cos(robot.theta), robot.y + world.robot_radius * 1.25 * math.sin(robot.theta))
        pygame.draw.line(display, (234, 244, 255), world_pos(robot.x, robot.y), world_pos(*nose), 4)
        x = map_w + MARGIN * 2
        display.blit(title_font.render("RobustNav", True, (231, 244, 255)), (x, 35))
        draw_label("Phase 1 Simulator", x, 80)
        draw_label(f"Map:       {world.name}", x, 146)
        draw_label(f"Seed:      {seed}", x, 177)
        draw_label(f"Controller: expert", x, 208)
        status_color = (68, 214, 163) if simulation.status == "success" else (245, 197, 107) if simulation.status == "running" else (245, 126, 126)
        draw_label(f"Status:  {simulation.status.upper()}", x, 269, status_color)
        draw_label(f"Steps:     {simulation.steps}", x, 307)
        draw_label(f"Time:      {simulation.steps * simulation.dt:6.1f} s", x, 338)
        draw_label(f"Distance:  {simulation.traveled:6.2f} m", x, 369)
        draw_label(f"v:         {robot.v:.2f} m/s", x, 418)
        draw_label(f"omega:     {robot.omega:.2f} rad/s", x, 449)
        draw_label("12 distance rays", x, 517, (107, 200, 219))
        draw_label("SPACE  pause/resume", x, 593)
        draw_label("V      toggle rays", x, 624)
        draw_label("P      save screenshot", x, 655)
        draw_label("ESC    quit", x, 686)
        pygame.transform.smoothscale(display, screen_size, screen)
        pygame.display.flip()
    pygame.quit()
