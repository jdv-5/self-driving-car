from src.environment import Circuit_generator, Game, Car, Collision_system, Spatial_grid
from src.ai import Car_brain, Genetics_algs
from src import ENVRMENT, EVOL, BRAIN, SAVE, rng
from src import save_checkpnt, load_checkpnt, save_gen
from pathlib import Path
import pygame
import numpy as np



class Trainer:

    def __init__(self):

        self.CHECKPOINT_PATH = Path(__file__).resolve().parent.parent / "saves" / "checkpoint.pth"
        self.BEST_GEN_PATH = Path(__file__).resolve().parent.parent / "saves" / "best_gen.pth"

        self.load_checkpoint = SAVE['load_checkpoint']


        self.rng_state = np.random.default_rng(rng)

        self.n_gen = 1

        self.envrment = ENVRMENT
        self.brain = BRAIN
        self.evol = EVOL

        self.car = self.envrment['CAR']

        if self.load_checkpoint:

            self.poblation_weights, params = load_checkpnt(path=self.CHECKPOINT_PATH)

            self.brain = params[0]

            self.car = params[1]

            self.n_gen = params[2]

            mutation_power_decay = self.evol['mutation_power'] - self.n_gen * self.evol['decay']

            if mutation_power_decay <= 0 :

                mutation_power_decay = self.evol['mutation_power']

                print('\nmutation power is less than 0 due to decay, it has been defined using the original mutation power')

            self.evol['mutation_power'] = mutation_power_decay

            self.rng_state = np.random.default_rng(params[3])

        self.max_gens = self.evol['generations']

        self.debug = self.envrment['DEBUG']

        fps = self.envrment['fps']

        screen_width = self.envrment['screen_width']
        screen_height = self.envrment['screen_height']

        car_size = self.envrment['CAR']['size']
        circuit = self.envrment['CIRCUIT']

        fitness_functs = {
            "dist_traveled" : lambda car: car.speed * car.actual_dt,
            "dist_traveled_time_penalty" : lambda car: car.speed * car.actual_dt - car.actual_dt,
            "speed" : lambda car: car.speed,
            "speed_squared" : lambda car: car.speed * car.speed,
            "dist_plus_speed" : lambda car: car.speed * car.actual_dt + car.speed,
            "dist_plus_speed_squared" : lambda car: car.speed * car.actual_dt + (car.speed * car.speed)
        }

        car_image_path = Path(__file__).resolve().parent.parent / "images" / "car.png"
        self.car_image = pygame.transform.scale(pygame.image.load(car_image_path), (car_size, car_size))


        self.genetic = Genetics_algs(self.evol['n_selection'], self.evol['n_poblation'], self.evol['n_elitism'], self.evol['n_parents'], self.evol['cross_prob']
                                     ,self.evol['decay'], self.evol['mutation_croms_prob'], self.evol['mutation_power'], self.evol['mutation_prob'], rng=self.rng_state)


        self.circuit = Circuit_generator(separate_angle=circuit['separation_angle'], rang_scale_y=circuit['rang_scale_y'], rang_scale_x=circuit['rang_scale_x'], 
                                        num_central_lines=circuit['num_central_lines'], central_lines_separation=circuit['central_lines_separation'], 
                                        border_width=circuit['border_width'], chaikin_iters=circuit['chaikin_iters'], center_coords=(screen_width/2, screen_height/2),
                                        num_checkpoints=circuit['num_checkpoints'])

        grid = Spatial_grid(cell_size=100, window_dim=(screen_width, screen_height), debug=self.debug['spatial_grid'])

        self.cols = Collision_system(circuit=self.circuit, grid=grid, car_width=car_size * 0.35, car_height=car_size * 0.7, debug_car_cols=self.debug['cars_cols'])

        self.game = Game(scrn_width=screen_width, scrn_height=screen_height, circuit=self.circuit, cols=self.cols, fitness=fitness_functs[self.evol['fitness']],
                         eval_time_limit=self.envrment['eval_time_limit'], no_moving_time_limit=self.envrment['no_moving_time_limit'], 
                         num_checkpoints=circuit['num_checkpoints'], n_gen=self.n_gen, fps=fps)

        self.cars = None

        self.rng = rng


    def ini_poblation(self):

        n_poblation = self.evol['n_poblation']

        mid_idx_point = len(self.circuit.central_points) // 2

        ini_point = pygame.math.Vector2(self.circuit.central_points[mid_idx_point])
        next_point = pygame.math.Vector2(self.circuit.central_points[mid_idx_point + 1])

        tang = next_point - ini_point

        ini_angle = np.atan2(tang.y, tang.x)


        self.cars = [Car(car_brain=Car_brain(self.brain['nn_structure']), 
                         
                         faccelerate=self.car['forward_acceleration'], baccelerate=self.car['backward_acceleration'], 
                         maxf_velocity=self.car['max_forward_velocity'], maxb_velocity=self.car['max_backward_velocity'], angle_speed=self.car['angular_velocity'], 
                         friccion_factor=self.car['friccion_factor'], drift=self.car['drift'],

                         angle_rays=self.car['separation_angle_rays'], n_rays=self.car['n_rays'], max_ray_distance=self.car['max_ray_distance'], 

                         ini_coords=ini_point, ini_rot=ini_angle, 

                         image=self.car_image, raycasts_debug=self.debug['cars_raycasts']) for _ in range(n_poblation)]

        n_parameters = self.genetic.get_num_parameters()

        if self.load_checkpoint:
            self.poblation_weights = self.genetic._copy_weights(cars=self.cars, weights=self.poblation_weights)

            return self

        self.poblation_weights = self.genetic._copy_weights(self.cars, weights=[self.rng_state.standard_normal(size=n_parameters) for _ in range(len(self.cars))])

        return self



    def step(self):

        if self.cars is None:

            raise RuntimeError('First initialize the poblation with the method: "ini_poblation"')


        scores = self.game.evaluate_cars(self.cars)

        self.poblation_weights = self.genetic.evol(cars=self.cars, poblation_weights=self.poblation_weights, scores=scores)

        self.genetic._copy_weights(self.cars, self.poblation_weights)


        if  SAVE['checkpoint_every'] > 0 and self.n_gen % SAVE['checkpoint_every'] == 0:

            params = (self.brain, self.envrment['CAR'], self.n_gen, rng)

            save_checkpnt(poblation=self.poblation_weights, path=self.CHECKPOINT_PATH, parameters=params)


        if  SAVE['best_gen_every'] > 0 and self.n_gen % SAVE['best_gen_every'] == 0:

            idx_best_gen = np.argmax(scores)

            best_car_weights = self.poblation_weights[idx_best_gen]

            car_config = self.envrment['CAR']

            car_config['nn_structure'] = self.brain['nn_structure']

            save_gen(self.BEST_GEN_PATH, best_car_weights, car_config)


        self.n_gen += 1

    def train(self):

        for _ in range(self.max_gens):

            self.step()