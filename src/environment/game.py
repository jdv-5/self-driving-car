import pygame 
import math
import torch
import numpy as np
from src.environment.circuit import Circuit_generator


class Spatial_grid:

    def __init__(self, cell_size: float, window_dim: tuple, debug=False):

        self.cell_size = cell_size
        self.window_dim = window_dim

        self.debug = debug

        cxs = self.window_dim[0] // self.cell_size
        cys = self.window_dim[1] // self.cell_size
        self.grid = {(cx, cy) : (set(), set()) for cx in range(0, cxs + 1) for cy in range(0, cys + 1)}


    def debug_grid(self, screen, pos=None):
    
        x_wind, y_wind = self.window_dim

        x_steps = x_wind // self.cell_size
        y_steps = y_wind // self.cell_size

        if pos is not None:
            cell = (pos[0] // self.cell_size, pos[1] // self.cell_size)

            for border in (0,1):
                if cell in self.grid:
                    for seg in self.grid[cell][border]:

                        pygame.draw.line(screen, (230, 230, 230), seg[0], seg[1], 2)


        for x_step in range(0, x_steps + 1):

            for y_step in range(0, y_steps + 1):

                point = (self.cell_size * x_step, self.cell_size * y_step)

                pygame.draw.line(screen, (170, 170, 170), point, (self.cell_size * (x_step + 1), self.cell_size * y_step))

                pygame.draw.line(screen, (170, 170, 170), point, (self.cell_size * x_step , self.cell_size * (y_step + 1)))


    def get_nearby_segments(self, pos: tuple):

        cx = int(pos[0] // self.cell_size)
        cy = int(pos[1] // self.cell_size)

        left_segments = set()
        right_segments = set()

        for dx in (-1, 0, 1):

            for dy in (-1, 0, 1):

                cell = (cx + dx, cy + dy)

                if cell in self.grid:

                    left_segments.update(self.grid[cell][0])
                    right_segments.update(self.grid[cell][1])

        return left_segments, right_segments

    def get_ray_segments(self, origin, direction, max_distance, screen=None):

        direction_x, direction_y = direction
        direction_length = math.hypot(direction_x, direction_y)

        if max_distance <= 0 or direction_length == 0:
            return set(), set()

        direction_x /= direction_length
        direction_y /= direction_length

        cell_x = math.floor(origin[0] / self.cell_size)
        cell_y = math.floor(origin[1] / self.cell_size)
        step_x = 1 if direction_x > 0 else -1
        step_y = 1 if direction_y > 0 else -1

        if direction_x == 0:
            t_delta_x = math.inf
            t_max_x = math.inf
        else:
            t_delta_x = self.cell_size / abs(direction_x)
            boundary_x = (cell_x + (1 if step_x > 0 else 0)) * self.cell_size
            t_max_x = (boundary_x - origin[0]) / direction_x

        if direction_y == 0:
            t_delta_y = math.inf
            t_max_y = math.inf
        else:
            t_delta_y = self.cell_size / abs(direction_y)
            boundary_y = (cell_y + (1 if step_y > 0 else 0)) * self.cell_size
            t_max_y = (boundary_y - origin[1]) / direction_y

        left_segments = set()
        right_segments = set()
        visited_cells = set()
        along_vertical_boundary = direction_x == 0 and math.isclose(
            origin[0] / self.cell_size,
            round(origin[0] / self.cell_size),
        )
        along_horizontal_boundary = direction_y == 0 and math.isclose(
            origin[1] / self.cell_size,
            round(origin[1] / self.cell_size),
        )

        def add_cell(cx, cy):
            cells = [(cx, cy)]
            if along_vertical_boundary:
                cells.append((cx - 1, cy))
            if along_horizontal_boundary:
                cells.append((cx, cy - 1))
            if along_vertical_boundary and along_horizontal_boundary:
                cells.append((cx - 1, cy - 1))

            for cell in cells:
                if cell in visited_cells:
                    continue

                visited_cells.add(cell)
                cell_segments = self.grid.get(cell)
                if cell_segments is not None:
                    left_segments.update(cell_segments[0])
                    right_segments.update(cell_segments[1])

        add_cell(cell_x, cell_y)

        if math.isclose(origin[0] / self.cell_size, round(origin[0] / self.cell_size)):
            add_cell(cell_x - 1, cell_y)
        if math.isclose(origin[1] / self.cell_size, round(origin[1] / self.cell_size)):
            add_cell(cell_x, cell_y - 1)
            if math.isclose(origin[0] / self.cell_size, round(origin[0] / self.cell_size)):
                add_cell(cell_x - 1, cell_y - 1)

        while min(t_max_x, t_max_y) <= max_distance:
            if math.isclose(t_max_x, t_max_y, rel_tol=1e-12, abs_tol=1e-12):
                crossing_distance = t_max_x
                add_cell(cell_x + step_x, cell_y)
                add_cell(cell_x, cell_y + step_y)
                cell_x += step_x
                cell_y += step_y
                t_max_x += t_delta_x
                t_max_y += t_delta_y
            elif t_max_x < t_max_y:
                crossing_distance = t_max_x
                cell_x += step_x
                t_max_x += t_delta_x
            else:
                crossing_distance = t_max_y
                cell_y += step_y
                t_max_y += t_delta_y

            add_cell(cell_x, cell_y)

            if screen is not None:
                crossing = (
                    origin[0] + direction_x * crossing_distance,
                    origin[1] + direction_y * crossing_distance,
                )
                pygame.draw.circle(screen, (255, 255, 255), crossing, 5)

        return left_segments, right_segments




    def build_grid(self, left_border, right_border):

        cxs = self.window_dim[0] // self.cell_size
        cys = self.window_dim[1] // self.cell_size

        for cy in range(cys + 1):
            for cx in range(cxs + 1):

                self.grid[(cx, cy)][0].clear()
                self.grid[(cx, cy)][1].clear()


        for idx_border, border in enumerate((left_border, right_border)):

            n = len(border)

            for idx_segment in range(n):

                p1 = pygame.math.Vector2(border[idx_segment])
                p2 = pygame.math.Vector2(border[(idx_segment + 1) % n])

                x_min, x_max = min(p1.x, p2.x), max(p1.x, p2.x)
                y_min, y_max = min(p1.y, p2.y), max(p1.y, p2.y)

                cx_min = int(x_min // self.cell_size)
                cx_max = int(x_max // self.cell_size)

                cy_min = int(y_min // self.cell_size)
                cy_max = int(y_max // self.cell_size)

                for cx in range(cx_min, cx_max + 1):

                    for cy in range(cy_min, cy_max + 1):

                        if (cx, cy) in self.grid:

                            self.grid[(cx, cy)][idx_border].add(((p1.x, p1.y), (p2.x, p2.y)))




class Collision_system:

    def __init__(self, circuit: Circuit_generator, grid: Spatial_grid, car_width, car_height, debug_car_cols=False, checkpoints=True):
        
        self.circuit = circuit
        self.grid = grid

        self.car_width = car_width
        self.car_height = car_height

        self.debug_car_cols = debug_car_cols
        self.checkpoints = checkpoints



    def _get_rect_corners(self, center, angle):
        centro_vec = pygame.math.Vector2(center)
        mitad_w, mitad_h = self.car_width / 2, self.car_height / 2
        

        esquinas_locales = [
            pygame.math.Vector2(-mitad_w, -mitad_h), # Up-left
            pygame.math.Vector2( mitad_w, -mitad_h), # Up-right
            pygame.math.Vector2( mitad_w,  mitad_h), # Down-right
            pygame.math.Vector2(-mitad_w,  mitad_h)  # Down-left
        ]
        
        return [centro_vec + esquina.rotate(-angle) for esquina in esquinas_locales]


    def _polygon_collision(self, poly_a, poly_b):

        verts_a = [pygame.math.Vector2(p) for p in poly_a]
        verts_b = [pygame.math.Vector2(p) for p in poly_b]

        for poligono in (verts_a, verts_b):
            for i in range(len(poligono)):
                p1 = poligono[i]
                p2 = poligono[(i + 1) % len(poligono)]
                
                arista = p2 - p1
                eje = pygame.math.Vector2(-arista.y, arista.x)
                if eje.length_squared() == 0:
                    continue

                proy_a = [v.dot(eje) for v in verts_a]
                proy_b = [v.dot(eje) for v in verts_b]

                if max(proy_a) < min(proy_b) or max(proy_b) < min(proy_a):
                    return False

        return True

    def raycast_collision(self, origin, direction, max_distance: float, debug=False):

        p1 = pygame.math.Vector2(origin[0], origin[1])
        r = pygame.math.Vector2(direction[0], direction[1]) * max_distance
        
        nearest_impact = None
        short_dist = max_distance

        segments = self.grid.get_ray_segments(origin=origin, direction=direction, max_distance=max_distance)

        for border in segments:

            for segment in border:
                p3 = pygame.math.Vector2(segment[0])
                p4 = pygame.math.Vector2(segment[1])
                          

                s = p4 - p3
                dem = r.cross(s)
                

                if dem == 0:
                    continue

                qp = p3 - p1
                t = qp.cross(s) / dem
                u = qp.cross(r) / dem


                if 0 <= t <= 1 and 0 <= u <= 1:
                    distancia = t * max_distance
                    if distancia < short_dist:
                        short_dist = distancia
                        nearest_impact = p1 + r * t


        if debug:
            return short_dist, nearest_impact

        return short_dist

 

        
    def debug_cols(self, screen, collision_color, no_collision_color, cars, idx_cols=None):

        for idx_car, car in enumerate(cars):

            corners = self._get_rect_corners(center=(car.x, car.y), angle=-car.angle)

            color = no_collision_color

            if idx_cols != None and idx_car in idx_cols:
                color = collision_color  
            
            pygame.draw.polygon(screen, color, corners, width=3)


    def eval_cols(self, cars) -> list[int]:

        idx_cols = []
        idx_checkpoints = []

        for idx_car, car in enumerate(cars):

            corners = self._get_rect_corners(center=(car.x, car.y), angle=-car.angle)

            segments = self.grid.get_nearby_segments((car.x, car.y))

            close = False

            for side_border in segments:

                for seg in side_border:
                    
                    if self._polygon_collision(seg, corners):

                        idx_cols.append(idx_car)
                        close = True
                        break  

                    if close:
                        break  
                if close:
                    break 

            if self.checkpoints:
                for idx_seg, seg in enumerate(self.circuit.checkpoint_segs):

                    if self._polygon_collision(seg, corners):
                        
                        idx_checkpoints.append((idx_car, idx_seg))

        if len(idx_cols) == 0:
            idx_cols = None

        if len(idx_checkpoints) == 0:
            idx_checkpoints = None


        if self.checkpoints:
            return idx_cols, idx_checkpoints

        return idx_cols


class Car_player:

    def __init__(self, faccelerate, baccelerate, maxf_velocity, maxb_velocity, angle_speed, friccion_factor, drift, ini_coords, ini_rot, image):

        self.x, self.y = ini_coords
    
        self.faccelerate = faccelerate
        self.baccelerate = baccelerate
        self.maxf_velocity = maxf_velocity
        self.maxb_velocity = maxb_velocity
        self.angle_speed = angle_speed
        self.friccion_factor = friccion_factor
        self.drift = drift
        self.deleted = False

        self.ini_rot = ini_rot

        self.angle = ini_rot
        self.xvelocity = 0
        self.yvelocity = 0

        self.image = image

        self.old_x = 0
        self.old_y = 0


    def delete(self):

        self.deleted = True


    def revive(self):

        self.deleted = False
        return self

    def update(self, keys, dt):

        if self.deleted == True:

            return self

        dt_factor = dt * 60

        angle = math.radians(self.angle - 90)
        fx = math.cos(angle)
        fy = math.sin(angle)
        rx = -fy
        ry = fx

        vel_frontal = self.xvelocity * fx + self.yvelocity * fy
        speed = math.hypot(self.xvelocity, self.yvelocity)

        if speed > 0.15:
            direction = 1.0 if vel_frontal >= -0.05 else -1.0
            factor_giro = min(1.0, speed / 2.2)

            if keys[pygame.K_LEFT] or keys[pygame.K_a]:
                self.angle -= self.angle_speed * factor_giro * direction * dt_factor
            if keys[pygame.K_RIGHT] or keys[pygame.K_d]:
                self.angle += self.angle_speed * factor_giro * direction * dt_factor

        angle = math.radians(self.angle - 90)
        fx = math.cos(angle)
        fy = math.sin(angle)
        rx = -fy
        ry = fx

        accelerating = False
        backward = False
        if keys[pygame.K_UP] or keys[pygame.K_w]:
            self.xvelocity += fx * self.faccelerate * dt_factor
            self.yvelocity += fy * self.faccelerate * dt_factor
            accelerating = True
        if keys[pygame.K_DOWN] or keys[pygame.K_s]:
            self.xvelocity -= fx * self.baccelerate * dt_factor
            self.yvelocity -= fy * self.baccelerate * dt_factor
            accelerating = True
            backward = True


        vel_frontal = self.xvelocity * fx + self.yvelocity * fy
        vel_lateral = self.xvelocity * rx + self.yvelocity * ry
        vel_lateral *= self.drift ** dt_factor


        if vel_frontal > self.maxf_velocity:
            vel_frontal = self.maxf_velocity
        elif vel_frontal < -self.maxb_velocity:
            vel_frontal = -self.maxb_velocity


        self.xvelocity = (fx * vel_frontal + rx * vel_lateral) * (self.friccion_factor ** dt_factor)
        self.yvelocity = (fy * vel_frontal + ry * vel_lateral) * (self.friccion_factor ** dt_factor)

        speed = math.hypot(self.xvelocity, self.yvelocity)

        if not accelerating and speed < 0.06:
            self.xvelocity, self.yvelocity = 0.0, 0.0

        self.old_x = self.x
        self.old_y = self.y
 
        self.x += self.xvelocity * dt_factor
        self.y += self.yvelocity * dt_factor


        return self

    def draw(self, screen):

        rot_image = pygame.transform.rotate(self.image, -self.angle)   
        rot_image.fill(color=(200, 130, 130, 255), special_flags=pygame.BLEND_RGBA_MULT)

        rect = rot_image.get_rect(center=(self.x, self.y))

        screen.blit(rot_image, rect) 

        return self


class Car(pygame.sprite.Sprite):

    def __init__(self, car_brain, faccelerate, baccelerate, maxf_velocity, maxb_velocity, angle_speed, friccion_factor, drift, ini_coords, ini_rot,
                    angle_rays, n_rays, max_ray_distance, image, raycasts_debug=False, rng=np.random.default_rng()):

        super().__init__()

        self.x, self.y = ini_coords

        self.faccelerate = faccelerate
        self.baccelerate = baccelerate
        self.maxf_velocity = maxf_velocity
        self.maxb_velocity = maxb_velocity
        self.angle_speed = angle_speed
        self.friccion_factor = friccion_factor
        self.drift = drift
        self.deleted = False

        self.speed = 0.0
        self.backward = False

        self.stop = False


        self.raycasts_debug = raycasts_debug
        self.angle_rays = angle_rays
        self.n_rays = n_rays
        self.max_ray_distance = max_ray_distance

        if raycasts_debug:
            self.raycasts_impacts = [(0,0) for _ in range(n_rays)]


        self.brain = car_brain

        self.color_filter = (120, 120, 120)

        self.angle = ini_rot
        self.xvelocity = 0
        self.yvelocity = 0

        # possible variables that could be useful for the fitness method
        self.actual_traveled_dist = 0
        self.actual_dt = 0

        self.next_checkpoint_idx = 0

        self.original_image = image
        self.image = image
        self.rect = self.image.get_rect(center=(self.x, self.y))


    def delete(self):

        self.deleted = True


    def _new_checkpoint_idx(self, new_idx: int):

        self.next_checkpoint_idx = new_idx


    def _raycasts(self, cols: Collision_system):

        dists = [0 for _ in range(self.n_rays)]
        if self.raycasts_debug:
            impacts = []

        if self.n_rays == 1:
            angles = [self.angle - 90]
        else:
            separate_angle = self.angle_rays / (self.n_rays - 1)
            angles = [
                self.angle + ((180 - self.angle_rays) * 0.5)
                + separate_angle * idx_ray + 180
                for idx_ray in range(self.n_rays)
            ]

        for idx_ray, angle in enumerate(angles):

            rad = math.radians(angle)
            sin = math.sin(rad)
            cos = math.cos(rad)

            if self.raycasts_debug:

                impact_inf = cols.raycast_collision((self.x, self.y), (cos, sin), max_distance=self.max_ray_distance, debug=self.raycasts_debug)

                if hasattr(impact_inf, '__len__'):
                    dists[idx_ray] = impact_inf[0]
                    impact = impact_inf[1]

                    impacts.append(impact if impact is not None else (cos * self.max_ray_distance + self.x, sin * self.max_ray_distance + self.y))

                else:
                    dists[idx_ray] = impact_inf

                    impacts.append((cos * self.max_ray_distance + self.x, sin * self.max_ray_distance + self.y))          

                continue

            dists[idx_ray] = cols.raycast_collision((self.x, self.y), (cos, sin), max_distance=self.max_ray_distance)


        if self.raycasts_debug:
            self.raycasts_impacts = impacts

        return dists


    def revive(self):

        self.deleted = False
        return self



    def update(self, cols, dt):

        if self.deleted == True:
            self.image = pygame.transform.rotate(self.original_image, -self.angle)       
            self.rect = self.image.get_rect(center=(self.x, self.y))

            self.image.fill(color=self.color_filter, special_flags=pygame.BLEND_RGBA_MULT)
            self.image.set_alpha(120)

            return self

        dt_factor = dt * 60

        angle = math.radians(self.angle - 90)
        fx = math.cos(angle)
        fy = math.sin(angle)
        rx = -fy
        ry = fx

        forward_vel = self.xvelocity * fx + self.yvelocity * fy
        speed = math.hypot(self.xvelocity, self.yvelocity)
        turn_factor = min(1.0, speed / 2.2)

        dists = self._raycasts(cols=cols)

        state = torch.tensor(dists, dtype=torch.float)

        state /= self.max_ray_distance

        state = torch.cat((state, torch.tensor([speed/self.maxf_velocity,  2 * ( (turn_factor - 1.0) / (self.maxf_velocity - 1.0) ) - 1])))

        self.brain.eval()
        with torch.no_grad():
            move_decision, turn_decision = self.brain(state)

        if speed > 0.15:
            direction = 1.0 if forward_vel >= -0.05 else -1.0

            if turn_decision <= -0.33:
                self.angle -= self.angle_speed * turn_factor * direction * dt_factor
            elif turn_decision >= 0.33:
                self.angle += self.angle_speed * turn_factor * direction * dt_factor

        angle = math.radians(self.angle - 90)
        fx = math.cos(angle)
        fy = math.sin(angle)
        rx = -fy
        ry = fx

        accelerating = False

        if move_decision >= 0.33:
            self.xvelocity += fx * self.faccelerate * dt_factor
            self.yvelocity += fy * self.faccelerate * dt_factor
            accelerating = True
            self.stop = False
            self.backward = False
        elif move_decision <= -0.33:
            self.xvelocity -= fx * self.baccelerate * dt_factor
            self.yvelocity -= fy * self.baccelerate * dt_factor
            accelerating = True
            self.stop = False
            self.backward = True


        forward_vel = self.xvelocity * fx + self.yvelocity * fy
        side_vel = self.xvelocity * rx + self.yvelocity * ry
        side_vel *= self.drift ** dt_factor


        if forward_vel > self.maxf_velocity:
            forward_vel = self.maxf_velocity
        elif forward_vel < -self.maxb_velocity:
            forward_vel = -self.maxb_velocity


        self.xvelocity = (fx * forward_vel + rx * side_vel) * (self.friccion_factor ** dt_factor)
        self.yvelocity = (fy * forward_vel + ry * side_vel) * (self.friccion_factor ** dt_factor)

        if not accelerating and math.hypot(self.xvelocity, self.yvelocity) < 0.06:
            self.xvelocity, self.yvelocity = 0.0, 0.0
            self.stop = True


        self.old_x = self.x
        self.old_y = self.y

        self.x += self.xvelocity * dt_factor
        self.y += self.yvelocity * dt_factor

        self.speed = speed

        self.actual_traveled_dist = speed * dt
        self.actual_dt = dt

        self.image = pygame.transform.rotate(self.original_image, -self.angle)   
        self.image.set_alpha(200)    
        self.rect = self.image.get_rect(center=(self.x, self.y))

        return self


class Game:

    def __init__(self, scrn_width, scrn_height, circuit: Circuit_generator, cols: Collision_system, fitness, eval_time_limit, no_moving_time_limit, num_checkpoints,
                 n_gen, fps):


        self.WIDTH = scrn_width
        self.HEIGHT = scrn_height

        self.eval_time_limit = eval_time_limit
        self.no_moving_time_limit = no_moving_time_limit

        self.num_checkpoints = num_checkpoints

        self.n_gen =  n_gen

        self.fps = fps

        self._fitness = fitness

        pygame.font.init()
        self.screen = pygame.display.set_mode((self.WIDTH, self.HEIGHT))
        self.time = pygame.time.Clock()

        self.font_gen = pygame.font.Font(None, size=40)

        pygame.display.set_caption("train self-driving car")

        self.circuit = circuit
        self.cols = cols

        self.sprites_cars = None

        self.circuit.generate_circuit()
        self.cols.grid.build_grid(self.circuit.left_border, self.circuit.right_border)



    def draw(self, cars):

        self.screen.fill((20, 150, 50))

        self.circuit.draw(self.screen)

        if cars[0].raycasts_debug:

            for car in cars:
                if car.deleted == False:
                    for impact in car.raycasts_impacts:

                        pygame.draw.line(self.screen, (230, 230, 230), (car.x, car.y), impact, 2)


        self.sprites_cars.draw(self.screen)     


        if self.cols.debug_car_cols:

            self.cols.debug_cols(self.screen, (200, 30, 30), (30, 200, 30), cars)


        if self.cols.grid.debug:

            self.cols.grid.debug_grid(self.screen)


        pygame.draw.rect(self.screen, (220, 220, 220), (0, 0, 300, 50))

        surf = self.font_gen.render(f"Generations: {self.n_gen}", True, (20, 20, 20))

        self.screen.blit(surf, (20, 15))

        pygame.display.flip()



    def restart(self, cars):

        self.circuit.generate_circuit()
        self.cols.grid.build_grid(self.circuit.left_border, self.circuit.right_border)

        mid_idx_point = len(self.circuit.central_points) // 2

        ini_point = pygame.math.Vector2(self.circuit.central_points[mid_idx_point])
        next_point = pygame.math.Vector2(self.circuit.central_points[mid_idx_point - 3])

        tang = next_point - ini_point

        ini_angle = np.rad2deg(np.atan2(tang.y, tang.x)) - 90


        for car in cars:

            car.x, car.y = ini_point
            car.angle = ini_angle

            car.xvelocity = 0
            car.yvelocity = 0

            car.revive()


    def evaluate_cars(self, cars):

        if self.sprites_cars is None:
            self.sprites_cars = pygame.sprite.Group(cars)

        scores = np.zeros(len(cars))

        eval_time = 0
        time_no_moving = 0

        while True:

            dt = self.time.tick(self.fps) / 1000

            cars_stop = True
            cars_died = True

            eval_time += dt

            self.sprites_cars.update(self.cols, dt)

            idx_cols, idx_checks = self.cols.eval_cols(cars=cars)

            for event in pygame.event.get():

                if event.type == pygame.QUIT:
                    pygame.quit()
                    exit()


            for idx_car, car in enumerate(cars):


                if idx_cols != None and idx_car in idx_cols:
                    car.delete()

                if car.deleted == False:

                    plus_check = 0

                    if idx_checks is not None:
                        for idxs in idx_checks:
                            if idx_car == idxs[0] and car.next_checkpoint_idx == idxs[1]:

                                car._new_checkpoint_idx((idxs[1] + 1) % self.num_checkpoints)

                                plus_check = 15
                                break

                    scores[idx_car] += self._fitness(car) + plus_check              


                if car.stop == False and car.deleted == False:
                    cars_stop = False

                if car.deleted == False:
                    cars_died = False


            if cars_stop == True:
                time_no_moving += dt
            else:
                time_no_moving = 0.0


            self.draw(cars=cars)

            if (self.eval_time_limit - eval_time) <= 0.0 or (self.no_moving_time_limit - time_no_moving) <= 0.0 or cars_died:

                break

        self.restart(cars=cars)

        self.n_gen += 1

        return scores

