
# The brain is inmutable when you load the last checkpoint
BRAIN =  {
    "nn_structure" : (8, 5, 4),     ### WITHOUT COUNT THE OUTPUTS NEURONS (the output is always 6: forward, backward, left and right) 
                                    ### AND WITH AT LEAST 2 INPUTS (because there are 2 inputs by default: speed and angular velocity)
}

EVOL = {
    # Evolution specifications
    "n_poblation" : 50,
    "n_selection" : 5,
    "n_elitism" : 2,
    "n_parents" : 3,

    # Mutation and crossover specifications
    "cross_prob" : 0.5,      # probability of exchange a cromosome with the other genom
    "mutation_croms_prob" : 0.05,      # probability of add a value to a given cromosome (according to the normal distribution)
    "mutation_prob" : 0.9,      # probability of mutate a genom
    "mutation_power" : 0.2,     # the scale of the normal distribution 

    "decay" : 0.00002,      # the decrease of the mutation_power at each step gen

    "fitness" : "dist_traveled_time_penalty", # There are 4 fitness functions: "dist_traveled", "dist_traveled_time_penalty", "speed", "speed_squared", 
                                              # "dist_plus_speed" and "dist_plus_speed_squared"

    "generations" : 250

}

ENVRMENT = {
    "screen_width" : 1200,
    "screen_height" : 900,

    "fps" : 30,

    "eval_time_limit" : 20.0,
    "no_moving_time_limit" : 3.0,

    # The cars parameters are inmutable when you load the last checkpoint
    "CAR" : {
        "forward_acceleration" : 0.2, 
        "backward_acceleration" : 0.1, 
        "max_forward_velocity" : 4, 
        "max_backward_velocity" : 2, 
        "angular_velocity" : 2, 
        "friccion_factor" : 0.98, 
        "drift" : 0.8, 
        
        "separation_angle_rays" : 130,  # field of view angle
        "n_rays" : 6, 
        "max_ray_distance" : 500,

        'size' : 60
    },

    "CIRCUIT" : {
        "separation_angle" : 25,    # as it decreases, more bugs could the circuit have
        "rang_scale_y" : (75, 400),    # minimum and maximum range of the y-axis
        "rang_scale_x" : (200, 540),    # minimum and maximum range of the x-axis
        "num_central_lines" : 10,
        "central_lines_separation" : 7, 
        "border_width" : 80, 
        "chaikin_iters" : 3,    # as it increases, the resolution of the circuit increases

        "num_checkpoints" : 5
    },

    "DEBUG" : {
        "spatial_grid" : False,
        "cars_cols" : False,
        "cars_raycasts" : False
    }

}


SAVE = {
    # if you don't want to save put -1
    "checkpoint_every" : 1,
    "best_gen_every" : 1,

    "load_checkpoint" : True
}


rng = 777
