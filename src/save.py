from torch import load, save

def load_checkpnt(path):

    checkpoint = load(path, map_location='cpu', weights_only=False)

    params = checkpoint.pop('parameters')
    poblation = checkpoint.pop('poblation')

    return poblation, params


def save_checkpnt(poblation, path, parameters: dict):
    state = {}

    state['poblation'] = [gen for gen in poblation]
    state['parameters'] = parameters

    save(state, path)



def save_gen(path, car_weights, car_config):

    save({'car_weights' : car_weights, 'car_config' : car_config}, path)


def load_gen(path) -> tuple[list, dict]:

    gen = load(path, map_location='cpu', weights_only=False)

    car_weights = gen['car_weights']
    config = gen['car_config']

    # car.faccelerate = config['forward_acceleration']
    # baccelerate = config['backward_acceleration']
    # maxf_velocity = config['max_forward_velocity']
    # maxb_velocity = config['max_backward_velocity']
    # angle_speed = config['angular_velocity']
    # friccion_factor = config['friccion_factor']
    # drift = config['drift']

    # angle_rays = config['separation_angle_rays']
    # n_rays = config['n_rays']
    # max_ray_distance = config['max_ray_distance']

    return car_weights, config