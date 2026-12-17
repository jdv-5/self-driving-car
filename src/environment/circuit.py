import pygame
import math
import numpy as np


class Circuit_generator():

    def __init__(self, separate_angle: int, rang_scale_y: tuple[float], rang_scale_x: tuple[float], num_central_lines: int, central_lines_separation: int
                 , border_width: float, chaikin_iters: int, center_coords: tuple, num_checkpoints: int, checkpoints=True, rng=None):

        self.center_coords = center_coords

        # Parameters for generating random points
        self.separate_angle = separate_angle
        self.rang_scale_y = rang_scale_y
        self.rang_scale_x = rang_scale_x

        # Parameters for customizing the central line
        self.num_central_lines = num_central_lines
        self.central_lines_separation = central_lines_separation

        # Specify the width of the borders
        self.border_width = border_width

        # Parameters for customizing the chaikin algorithm
        self.chaikin_iters = chaikin_iters

        self.num_checkpoints = num_checkpoints
        self.checkpoints = checkpoints

        if rng is None:
            self.rng = np.random.default_rng()
        else:
            self.rng = np.random.default_rng(rng)


    def _generate_central_points(self) -> list:

        points = []

        for angle in range(0, 360, self.separate_angle):

            rad = math.radians(angle)

            sin = math.sin(rad) 
            cos = math.cos(rad)

            y = sin * self.rng.uniform(self.rang_scale_y[0], self.rang_scale_y[1]) + self.center_coords[1]
            x = cos * self.rng.uniform(self.rang_scale_x[0], self.rang_scale_x[1]) + self.center_coords[0]

            points.append((int(x), int(y)))

        return points

    def _miter_union(self, p0, p1, p2):

        left_points = []
        right_points = []

        epsilon = 1e-12
        miter_limit = 4.0

        u0 = (p1 - p0).normalize()
        u1 = (p2 - p1).normalize()

        n0 = pygame.math.Vector2(u0.y, -u0.x)
        n1 = pygame.math.Vector2(u1.y, -u1.x)

        for border_points, side in ((left_points, 1), (right_points, -1)):

            offset_n0 = n0 * side
            offset_n1 = n1 * side
            q0 = p1 + offset_n0 * self.border_width
            q1 = p1 + offset_n1 * self.border_width
            denominator = u0.cross(u1)

            if abs(denominator) <= epsilon:
                if u0.dot(u1) > 0:
                    join_points = [(q0 + q1) / 2]
                else:
                    join_points = [q0, q1]
            else:
                distance = (q1 - q0).cross(u1) / denominator
                miter = q0 + u0 * distance
                miter_length = (miter - p1).length()

                if miter_length <= miter_limit * abs(self.border_width):
                    join_points = [miter]
                else:
                    join_points = [q0, q1]

            for point in join_points:
                if not border_points or (point - border_points[-1]).length_squared() > 1e-12:
                    border_points.append(point)

        return left_points, right_points


    def _generate_border_points(self, circuit_points: list) -> list:

        left_points = []
        right_points = []

        points = []
        for point in circuit_points:
            point = pygame.math.Vector2(point)
            if not points or (point - points[-1]).length_squared() > 1e-12:
                points.append(point)

        if len(points) > 1 and (points[0] - points[-1]).length_squared() <= 1e-12:
            points.pop()

        n = len(points)
        if n < 3:
            return left_points, right_points

        miter_limit = 4.0
        epsilon = 1e-9

        self._total_length_path()
        

        for idx_point in range(n):

            p0 = points[(idx_point - 1) % n]
            p1 = points[idx_point]
            p2 = points[(idx_point + 1) % n]

            u0 = (p1 - p0).normalize()
            u1 = (p2 - p1).normalize()

            n0 = pygame.math.Vector2(u0.y, -u0.x)
            n1 = pygame.math.Vector2(u1.y, -u1.x)

            for border_points, side in ((left_points, 1), (right_points, -1)):

                offset_n0 = n0 * side
                offset_n1 = n1 * side
                q0 = p1 + offset_n0 * self.border_width
                q1 = p1 + offset_n1 * self.border_width
                denominator = u0.cross(u1)

                if abs(denominator) <= epsilon:
                    if u0.dot(u1) > 0:
                        join_points = [(q0 + q1) / 2]
                    else:
                        join_points = [q0, q1]
                else:
                    distance = (q1 - q0).cross(u1) / denominator
                    miter = q0 + u0 * distance
                    miter_length = (miter - p1).length()

                    if miter_length <= miter_limit * abs(self.border_width):
                        join_points = [miter]
                    else:
                        join_points = [q0, q1]

                for point in join_points:
                    if not border_points or (point - border_points[-1]).length_squared() > 1e-12:
                        border_points.append(point)



        return left_points, right_points


    def _chaikin(self, points: list) -> list:

        actual = list(points)

        for _ in range(self.chaikin_iters):

            nuevos = []
            n = len(actual)

            for i in range(n):
                p0 = actual[i]
                p1 = actual[(i + 1) % n]

                q = (0.75 * p0[0] + 0.25 * p1[0], 0.75 * p0[1] + 0.25 * p1[1])
                r = (0.25 * p0[0] + 0.75 * p1[0], 0.25 * p0[1] + 0.75 * p1[1])

                nuevos.append(q)
                nuevos.append(r)

            actual = nuevos

        return actual


    def _discont_lines(self, points: list) -> list:

        central_line = []

        line_cut = 0

        for _ in range(0, self.num_central_lines):

            line_frac = (len(points)) // self.num_central_lines

            central_line.append(points[line_cut + self.central_lines_separation:(line_cut + line_frac)])

            line_cut += line_frac


        return central_line


    def _segment_intersection(self, p1, p2, p3, p4, eps=1e-9):

        p1 = pygame.math.Vector2(p1)
        p2 = pygame.math.Vector2(p2)
        p3 = pygame.math.Vector2(p3)
        p4 = pygame.math.Vector2(p4)

        d1 = p2 - p1
        d2 = p4 - p3
        denom = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(denom) < eps:
            return None  # Paralelos o colineales

        diff = p3 - p1
        t = (diff[0] * d2[1] - diff[1] * d2[0]) / denom
        u = (diff[0] * d1[1] - diff[1] * d1[0]) / denom

        # Rango estricto (0, 1) para ignorar vértices compartidos
        if eps < t < 1.0 - eps and eps < u < 1.0 - eps:
            return p1 + t * d1
        return None


    def _remove_self_intersections(self, border: list, iters: int):

        pts = [point for point in border]

        for _ in range(iters):
            n = len(pts)
            for idx_vert in range(n):
                p1, p2 = pts[idx_vert], pts[(idx_vert + 1) % n]

                hit = False

                for idx_next_vert in range(idx_vert + 2, n):

                    if idx_vert == 0 and idx_next_vert == n - 1:
                        continue

                    p3, p4 = pts[idx_next_vert], pts[(idx_next_vert + 1) % n]

                    hit = self._segment_intersection(p1, p2, p3, p4)

                    if hit is not None:

                        if (idx_next_vert - idx_vert) < n / 2:

                            pts = pts[: idx_vert + 1] + [hit] + pts[idx_next_vert + 1 :]
                        else:

                            pts = [hit] + pts[idx_vert + 1 : idx_next_vert + 1]

                        hit = True
                        break

                if hit:
                    break


        return pts


    def _total_length_path(self):

        length = 0

        n = len(self.central_points)
        for idx in range(n):

            p1 = pygame.math.Vector2(self.central_points[idx])
            p2 = pygame.math.Vector2(self.central_points[(idx + 1) % n])

            dir = p2 - p1

            length += dir.length()


        return length


    def _generate_checkpoints(self):

        total_length = self._total_length_path()

        num_checkpoints = self.num_checkpoints

        length_steps = total_length / num_checkpoints

        points = []

        length = 0

        n = len(self.central_points)
        idx = n // 2

        while len(points) < num_checkpoints:

            p1 = pygame.math.Vector2(self.central_points[idx % n])
            p2 = pygame.math.Vector2(self.central_points[(idx - 1) % n])

            dir = p2 - p1

            length += dir.length()

            if length > length_steps:

                
                idx_left = np.argmin([point.distance_squared_to(p1) for point in self.left_border])
                idx_right = np.argmin([point.distance_squared_to(p1) for point in self.right_border])
                
                checkpoint = (self.left_border[idx_left], self.right_border[idx_right])

                points.append(checkpoint)

                length = 0


            idx += 1


        return points


    def generate_circuit(self):

        points = self._generate_central_points()

        chaikin_points = self._chaikin(points=points)

        self.central_points = chaikin_points

        border_points = self._generate_border_points(circuit_points=chaikin_points)

        left_border_points = self._remove_self_intersections(border_points[0], iters=10)
        right_border_points = self._remove_self_intersections(border_points[1], iters=10)

        central_line = self._discont_lines(chaikin_points)

        asphalt_polygon_coords = left_border_points + right_border_points
        asphalt_polygon_coords.append(right_border_points[0])
        asphalt_polygon_coords.append(left_border_points[-1])


        self.left_border = left_border_points
        self.right_border = right_border_points 

        self.central_line = central_line
        self.asphalt_polygon = asphalt_polygon_coords

        if self.checkpoints:
            self.checkpoint_segs = self._generate_checkpoints()

        return self


    def draw(self, screen):

        pygame.draw.lines(screen, (255, 80, 80), True, self.left_border, width=7)
        pygame.draw.lines(screen, (255, 80, 80), True, self.right_border, width=7)
        
        pygame.draw.polygon(screen, color=(22,22,22), points=self.asphalt_polygon)

        for lines in self.central_line:

            if len(lines) == 0:
                break

            pygame.draw.lines(screen, (230, 230, 230), False, lines, width=2)

        if self.checkpoints:
            for checkpoint in self.checkpoint_segs:

                pygame.draw.lines(screen, (180, 180, 70), False, checkpoint, 2)



if __name__ == '__main__':

    WIDTH = 1150
    HEIGHT = 720

    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption('algoritmo chaikin')

    generator = Circuit_generator(separate_angle=20, rang_scale_y=(100, 300), rang_scale_x=(200, 500), num_central_lines=10,
                                    central_lines_separation=5, border_width=70, chaikin_iters=3, center_coords=(WIDTH/2, HEIGHT/2), num_checkpoints=10)

    generator.generate_circuit()

    running = True

    while running == True:

        for event in pygame.event.get():

            if event.type == pygame.QUIT:
                running = False

        screen.fill((20,150,50))


        generator.draw(screen)


        pygame.display.flip()