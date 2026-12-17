
ENVRMENT_TEST = {
    "screen_width" : 1200,
    "screen_height" : 900,

    "fps" : 30,

    # THE AI CAR HAVE NOT PARAMETERS DUE TO THAT THE CAR HAVE THE SAME PARAMETERS AS THE GEN FILE SAVED

    "CIRCUIT" : {
        "separation_angle" : 25,    # as it decreases, more bugs could the circuit have
        "rang_scale_y" : (75, 400),    # minimum and maximum range of the y-axis
        "rang_scale_x" : (200, 540),    # minimum and maximum range of the x-axis
        "num_central_lines" : 10,
        "central_lines_separation" : 7, 
        "border_width" : 80, 
        "chaikin_iters" : 3,    # as it increases, the resolution of the circuit increases
    },

    "DEBUG" : {
        "spatial_grid" : False,
        "cars_cols" : False,
        "cars_raycasts" : False
    },

    "player" : False
}
