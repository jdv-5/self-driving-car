from src.environment import Collision_system, Circuit_generator, Spatial_grid, Car, Car_player
from src.ai import Car_brain, copy_weights
from src import ENVRMENT_TEST, load_gen
from pathlib import Path
import pygame
import numpy as np

class Tester:

    def __init__(self):

        BEST_GEN_PATH = Path(__file__).resolve().parent.parent / "saves" / "best_gen.pth"


        self.debug = ENVRMENT_TEST['DEBUG']

        self.fps = ENVRMENT_TEST['fps']

        screen_width = ENVRMENT_TEST['screen_width']
        screen_height = ENVRMENT_TEST['screen_height']

        circuit = ENVRMENT_TEST['CIRCUIT']

        self.screen = pygame.display.set_mode((screen_width, screen_height))
        self.clock = pygame.time.Clock()

        self.player = ENVRMENT_TEST['player']

        car_weights, car_config = load_gen(BEST_GEN_PATH)

        car_size = car_config['size']
        
        self.circuit = Circuit_generator(separate_angle=circuit['separation_angle'], rang_scale_y=circuit['rang_scale_y'], rang_scale_x=circuit['rang_scale_x'], 
                                        num_central_lines=circuit['num_central_lines'], central_lines_separation=circuit['central_lines_separation'], 
                                        border_width=circuit['border_width'], chaikin_iters=circuit['chaikin_iters'], center_coords=(screen_width/2, screen_height/2),
                                        num_checkpoints=0, checkpoints=False)

        grid = Spatial_grid(120, (screen_width, screen_height))
        
        self.cols = Collision_system(self.circuit, grid, car_width=car_size * 0.35, car_height=car_size * 0.7, debug_car_cols=self.debug['cars_cols'], checkpoints=False)

        self.circuit.generate_circuit()
        self.cols.grid.build_grid(self.circuit.left_border, self.circuit.right_border)


        mid_idx_point = len(self.circuit.central_points) // 2

        ini_point = pygame.math.Vector2(self.circuit.central_points[mid_idx_point])
        next_point = pygame.math.Vector2(self.circuit.central_points[mid_idx_point + 1])

        tang = next_point - ini_point

        ini_angle = np.atan2(tang.y, tang.x)

        car_image_path = Path(__file__).resolve().parent.parent / "images" / "car.png"
        self.car_image = pygame.transform.scale(pygame.image.load(car_image_path), (car_size, car_size))

        self.car = Car(car_brain=Car_brain(car_config['nn_structure']), 
                         
                         faccelerate=car_config['forward_acceleration'], baccelerate=car_config['backward_acceleration'], 
                         maxf_velocity=car_config['max_forward_velocity'], maxb_velocity=car_config['max_backward_velocity'], angle_speed=car_config['angular_velocity'], 
                         friccion_factor=car_config['friccion_factor'], drift=car_config['drift'],

                         angle_rays=car_config['separation_angle_rays'], n_rays=car_config['n_rays'], max_ray_distance=car_config['max_ray_distance'], 

                         ini_coords=ini_point, ini_rot=ini_angle, 

                         image=self.car_image, raycasts_debug=self.debug['cars_raycasts'])

        if self.player:
            self.car_player = Car_player(faccelerate=car_config['forward_acceleration'], baccelerate=car_config['backward_acceleration'], 
                                    maxf_velocity=car_config['max_forward_velocity'], maxb_velocity=car_config['max_backward_velocity'], 
                                    angle_speed=car_config['angular_velocity'], 
                                    friccion_factor=car_config['friccion_factor'], drift=car_config['drift'],
            
                                    ini_coords=ini_point, ini_rot=ini_angle, 
            
                                    image=self.car_image)


        copy_weights([self.car], [car_weights])


        self.sprite_car = pygame.sprite.GroupSingle(self.car)


    def _draw(self):

        self.screen.fill((20, 150, 50))

        self.circuit.draw(self.screen)

        self.sprite_car.draw(self.screen)

        if self.player:
            self.car_player.draw(self.screen)

        pygame.display.flip()


    def _restart(self):

        self.circuit.generate_circuit()
        self.cols.grid.build_grid(self.circuit.left_border, self.circuit.right_border)

        mid_idx_point = len(self.circuit.central_points) // 2

        ini_point = pygame.math.Vector2(self.circuit.central_points[mid_idx_point])
        next_point = pygame.math.Vector2(self.circuit.central_points[mid_idx_point - 3])

        tang = next_point - ini_point

        ini_angle = np.rad2deg(np.atan2(tang.y, tang.x)) - 90

        cars = (self.car, self.car_player) if self.player else [self.car]

        for car in cars:

            car.x, car.y = ini_point
            car.angle = ini_angle
            car.xvelocity = 0
            car.yvelocity = 0

            car.revive()



    def _update(self):

        while True:

            dt = self.clock.tick(self.fps) / 1000

            restart = False

            for event in pygame.event.get():

                if event.type == pygame.QUIT:
                    pygame.quit()
                    exit()

                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_RETURN:

                        restart = True

            if restart:
                break

            keys = pygame.key.get_pressed()

            self.sprite_car.update(self.cols, dt)

            if self.player:
                self.car_player.update(keys, dt)

            cars = (self.car, self.car_player) if self.player else [self.car]

            idx_cols = self.cols.eval_cols(cars)


            cars_deleted = True


            for idx_car, car in enumerate(cars):

                if idx_cols != None and idx_car in idx_cols:

                        car.delete()
                else:

                    cars_deleted = False



            self._draw()

            if cars_deleted:
                break

        self._restart()


    def play(self):

        while True:

            self._update()