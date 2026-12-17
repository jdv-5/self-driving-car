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
<summary>The remaining parameters</summary>

| Parameter | Description |
| :--- | :---: |
|  | |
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

  After of that, install all the packages from the requirements.txt file executing:

  `pip install -r requirements.txt`

 the "saves" directory has already checkpoint and best gen files by default, so you can start to train just executing the command: 
 
 `python train.py`

  And for testing the best gen only:

  `python test.py`


  
