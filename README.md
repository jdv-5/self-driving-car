<div align="center">
  <h1>Self Driving Car</h1>
</div>

<div align="center">
  <img src="assets/demo.gif" alt="Demo" width="500">
</div>

 This implementation uses the classic neuroevolution approach, which uses evolutive algorithms and neural networks with fixed topology. it also has a procedural circuit generator based on the chaikin algorithm, so that 
 the cars can really learn on almost any circuit generated.

## Features

- The collision system logic is made with a spatial hash grid to optimize the environment.
- There are two config files, config_test.py and config_train.py, each of which have hyperparameters for training and testing phase.
- All cars have at least two inputs: speed and angular velocity, in adittion to the raycasts (every time that you change the number of rays you`ll have to change the number of inputs in the neuronal network).
- The circuit contains a given number of checkpoints, so when a car passes it, the car receives a reward
- The neural network is multi-output and has always four outputs (forward, backward, left and right) it uses tanh as activation function

## Hyperparameters

<details>
<summary>Configuration Parameters</summary>


| Parameter | Type | Category | Description |
| :---: | :---: | :---: | :---: |
| `nn_structure` | `tuple[int]` | `BRAIN` | Architecture of the input and hidden layers (excluding the 6 fixed output neurons; requires at least 2 base inputs: speed and angular velocity). Immutable when loading a checkpoint. |
| `n_poblation` | `int` | `EVOL` | Total number of individuals (cars) in the population per generation. |
| `n_selection` | `int` | `EVOL` | Number of top-performing individuals selected for reproduction. |
| `n_elitism` | `int` | `EVOL` | Number of top individuals carried over unchanged to the next generation. |
| `n_parents` | `int` | `EVOL` | Number of parent genomes used to generate new offspring through crossover. |
| `cross_prob` | `float` | `EVOL` | Probability of exchanging a chromosome (gene) between genomes during crossover. |
| `mutation_croms_prob` | `float` | `EVOL` | Probability of mutating an individual chromosome by adding a value sampled from a normal distribution. |
| `mutation_prob` | `float` | `EVOL` | Overall probability that an entire genome is selected for mutation. |
| `mutation_power` | `float` | `EVOL` | Standard deviation (scale) of the normal distribution applied during mutation. |
| `decay` | `float` | `EVOL` | Amount by which `mutation_power` decreases at each generation step to fine-tune the search. |
| `fitness` | `str` | `EVOL` | Fitness function used to evaluate individuals (`"dist_traveled"`, `"dist_traveled_time_penalty"`, `"speed"`, `"speed_squared"`, `"dist_plus_speed"`, `"dist_plus_speed_squared"`). |
| `generations` | `int` | `EVOL` | Maximum number of generations the evolutionary algorithm will run. |
| `screen_width` | `int` | `ENVRMENT` | Width of the simulation window in pixels. |
| `screen_height` | `int` | `ENVRMENT` | Height of the simulation window in pixels. |
| `fps` | `int` | `ENVRMENT` | Frames per second (update rate) of the simulation. |
| `eval_time_limit` | `float` | `ENVRMENT` | Maximum time (in seconds) allowed to evaluate each generation. |
| `no_moving_time_limit` | `float` | `ENVRMENT` | Maximum time (in seconds) a car can remain stationary before being disqualified. |
| `forward_acceleration` | `float` | `ENVRMENT` -> `CAR` | Acceleration applied when the car moves forward. Immutable when loading a checkpoint. |
| `backward_acceleration` | `float` | `ENVRMENT` -> `CAR` | Acceleration applied when the car reverses. Immutable when loading a checkpoint. |
| `max_forward_velocity` | `int` / `float` | `ENVRMENT` -> `CAR` | Maximum allowed forward speed. Immutable when loading a checkpoint. |
| `max_backward_velocity` | `int` / `float` | `ENVRMENT` -> `CAR` | Maximum allowed reverse speed. Immutable when loading a checkpoint. |
| `angular_velocity` | `int` / `float` | `ENVRMENT` -> `CAR` | Turning speed of the vehicle. Immutable when loading a checkpoint. |
| `friccion_factor` | `float` | `ENVRMENT` -> `CAR` | Friction coefficient that gradually slows the car down when not accelerating. Immutable when loading a checkpoint. |
| `drift` | `float` | `ENVRMENT` -> `CAR` | Lateral drift factor of the vehicle while turning. Immutable when loading a checkpoint. |
| `separation_angle_rays` | `int` / `float` | `ENVRMENT` -> `CAR` | Total field-of-view angle covered by the car's raycast sensors. Immutable when loading a checkpoint. |
| `n_rays` | `int` | `ENVRMENT` -> `CAR` | Number of raycast sensors projected to detect track boundaries. Immutable when loading a checkpoint. |
| `max_ray_distance` | `int` / `float` | `ENVRMENT` -> `CAR` | Maximum detection range of each raycast sensor in pixels. Immutable when loading a checkpoint. |
| `size` | `int` | `ENVRMENT` -> `CAR` | Size of the vehicle in pixels. Immutable when loading a checkpoint. |
| `separation_angle` | `int` / `float` | `ENVRMENT` -> `CIRCUIT` | Separation angle between segments during procedural track generation (lower values may cause geometric artifacts). |
| `rang_scale_y` | `tuple[int, int]` | `ENVRMENT` -> `CIRCUIT` | Minimum and maximum scale range along the Y-axis for circuit generation. |
| `rang_scale_x` | `tuple[int, int]` | `ENVRMENT` -> `CIRCUIT` | Minimum and maximum scale range along the X-axis for circuit generation. |
| `num_central_lines` | `int` | `ENVRMENT` -> `CIRCUIT` | Number of base points/lines used to construct the track skeleton. |
| `central_lines_separation` | `int` | `ENVRMENT` -> `CIRCUIT` | Spacing between the central lines of the layout. |
| `border_width` | `int` | `ENVRMENT` -> `CIRCUIT` | Track width measured from the centerline to the boundaries. |
| `chaikin_iters` | `int` | `ENVRMENT` -> `CIRCUIT` | Number of Chaikin's algorithm iterations used to smooth track curves (higher values increase resolution). |
| `num_checkpoints` | `int` | `ENVRMENT` -> `CIRCUIT` | Number of checkpoints distributed along the track to measure progress. |
| `spatial_grid` | `bool` | `ENVRMENT` -> `DEBUG` | Toggles visualization of the spatial hash grid used for collision detection. |
| `cars_cols` | `bool` | `ENVRMENT` -> `DEBUG` | Toggles visualization of car collision boxes/boundaries. |
| `cars_raycasts` | `bool` | `ENVRMENT` -> `DEBUG` | Toggles visual rendering of each vehicle's sensor rays. |
| `checkpoint_every` | `int` | `SAVE` | Frequency (in generations) at which a full simulation checkpoint is saved (`-1` to disable). |
| `best_gen_every` | `int` | `SAVE` | Frequency (in generations) at which only the best individual is saved (`-1` to disable). |
| `load_checkpoint` | `bool` | `SAVE` | Determines whether to resume training from the last saved checkpoint (`True`) or start from scratch (`False`). |
| `rng` | `int` | `Global` | Random seed used to ensure reproducibility across experiments. |



</details>

## Project Structure

```text
|   .gitignore              # gitignore
|   LICENSE                 # repository license
|   requirements.txt        # requirements 
|   test.py                 # main testing file to test the best car from training
|   train.py                # main training file to evolve a given numbers of cars
+---assets                  # just a directory to save the demonstration gif                   
|       demo.gif               # the demonstration gif
|       
+---images                  # necessary images for training and testing phase
|       car.png                # the car image
|       
+---saves                   # directory to save  the best gen and checkpoints
|       best_gen.pth           # the file that contains the neural network weights of the best gen (best car)
|       checkpoint.pth         # the configuration of the training state (config_train.py) and weights of the cars neural networks
|       
+---src                     # main files 
|   |   config_test.py         # dictionaries of python to save hyperparameters in testing phase
|   |   config_train.py        # dictionaries of python to save hyperparameters in training phase
|   |   save.py                # methods to save and load checkpoints and gens (cars)
|   |   tester.py              # main class to execute the testing phase
|   |   trainer.py             # the main class to execute training phase and that groups others modules together
|   |   __init__.py
|   |   
|   +---ai                     # ai modules
|   |   |   brain.py             # the neural network of the cars made with pytorch
|   |   |   genetic.py           # evolution algorithms and a method to copy weights (list) to neural networks (tensors)
|   |   |   __init__.py      
|   |   |   
|   |                 
|   +---environment            # All the game modules
|   |   |   circuit.py           # circuit generator class
|   |   |   game.py              # the main environment file that handle the collisions and evaluate the cars
|   |   |   __init__.py
|   |   |   
```

 ## Quickstart

  First clone the repository inside a directory:

  `git clone https://github.com/jdv-5/self-driving-car.git`

  #### Environment
  &emsp;If you want, install a virtual environment:

  &emsp;`python -m venv .venv`

  &emsp;And activate it:

  &emsp;(Windows)
  &emsp;`.venv\Scripts\activate.bat`

  &emsp;(MacOs / Linux)
  &emsp;`source .venv/bin/activate`
  

  After of that, install all the packages from the requirements.txt file executing:

  `pip install -r requirements.txt`

 the "saves" directory has already checkpoint and best gen files by default, so you can start to train just executing the command: 
 
 `python train.py`

  And for testing the best gen only:

  `python test.py`


**Note: there could be bugs and errors, especially in circuit generation**


  
