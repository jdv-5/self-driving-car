<div align="center">
  <h1>Self Driving Car</h1>
</div>

<div align="center">
  <img src="assets/demo.gif" alt="Demo" width="500">
</div>

 This implementation uses the classic neuroevolution approach, which uses evolutive algorithms and neural networks with fixed topology. it also has a procedural circuit generator based on the chaikin algorithm, so that 
 the cars can really learn on any circuit generated.

## Features

- The collision system logic is made with a spatial hash grid to optimize the environment
- There are two config files, config_test.py and config_train.py, each one have the hyperparameters for the evolution algorithm (in the case of config_train.py), parameters of the circuit generation, etc
- All cars have at least two inputs: speed and angular velocity, in adittion to the raycasts (every time that you change the number of rays you`ll have to change the number of inputs in the neuronal network)


 ## Quickstart

  First clone the repository inside one directory:

  `git clone https://github.com/jdv-5/self-driving-car.git`

  First install all the packages from the requirements.txt file doing:

  `pip install -r requirements.txt`

 the "saves" directory has already the checkpoint and best gen files by default, so you can start to train just executing the command: 
 
 `python train.py`

  And for testing the best gen only:

  `python test.py`

## 

  
