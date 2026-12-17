import numpy as np
import torch
from src import BRAIN

def copy_weights(cars: list, weights: list):
    for idx_car, car in enumerate(cars):
        parameters_cut = 0
        linear_layers = [
            layer for layer in car.brain.layers
            if isinstance(layer, torch.nn.Linear)
        ]
        linear_layers.extend((car.brain.move_layer, car.brain.turn_layer))
        with torch.no_grad():
            for layer in linear_layers:
                for parameter in (layer.weight, layer.bias):
                    numel = parameter.numel()
                    values = weights[idx_car][parameters_cut:parameters_cut + numel]

                    parameter.copy_(
                        torch.as_tensor(values, dtype=parameter.dtype).view_as(parameter)
                    )
                    parameters_cut += numel

    return weights


class Genetics_algs:

    def __init__(self, n_selection, n_genoms, n_elitism, n_parents, cross_prob, 
                 decay, mutation_croms_prob, mutation_power, mutation_prob, rng=np.random.default_rng()):

        self.n_selection = n_selection
        self.n_parents = n_parents
        self.n_genoms = n_genoms
        self.n_elitism = n_elitism

        self.cross_prob = cross_prob
        self.mutation_croms_prob = mutation_croms_prob
        self.mutation_prob = mutation_prob
        self.mutation_power = mutation_power

        self.decay = decay

        self.rng = rng


    def _selection(self, scores: list):

        idxs_scores = []
        scores_selecters = []

        for idx_score in self.rng.integers(0, self.n_genoms, size=self.n_selection):
            scores_selecters.append(scores[idx_score])
            idxs_scores.append(idx_score)

        return idxs_scores[np.argmax(scores_selecters)]

    def _crossover(self, gena: list, genb: list):

        res_gen = []

        for idx_crom in range(len(gena)):

            if self.rng.random() < self.cross_prob:
                res_gen.append(gena[idx_crom])
            else:
                res_gen.append(genb[idx_crom])

        return res_gen

    def _mutation(self, gen: list):

        for idx_crom in range(len(gen)):

            if self.rng.random() < self.mutation_croms_prob:
                gen[idx_crom] += self.rng.normal(loc=0, scale=self.mutation_power)

        return gen

    def _copy_weights(self, cars: list, weights: list):
        for idx_car, car in enumerate(cars):
            parameters_cut = 0
            linear_layers = [
                layer for layer in car.brain.layers
                if isinstance(layer, torch.nn.Linear)
            ]
            linear_layers.extend((car.brain.move_layer, car.brain.turn_layer))
            with torch.no_grad():
                for layer in linear_layers:
                    for parameter in (layer.weight, layer.bias):
                        numel = parameter.numel()
                        values = weights[idx_car][parameters_cut:parameters_cut + numel]

                        parameter.copy_(
                            torch.as_tensor(values, dtype=parameter.dtype).view_as(parameter)
                        )
                        parameters_cut += numel

        return weights

    def get_num_parameters(self):

        nn_structure = BRAIN['nn_structure']

        n_parameters = sum(
            (nn_structure[idx] + 1) * nn_structure[idx + 1]
            for idx in range(len(nn_structure) - 1)
        ) + 2 * (nn_structure[-1] + 1)

        return n_parameters


    def evol(self, cars, poblation_weights: list, scores: list):

        greatest_genoms = [poblation_weights[greatest_idx] for greatest_idx in np.argpartition(scores, -self.n_elitism)[-self.n_elitism:]]

        parents = [poblation_weights[self._selection(scores)] for _ in range(self.n_parents)]

        poblation_weights = greatest_genoms


        for _ in range(self.n_genoms - self.n_elitism):

            parents1, parents2 = self.rng.choice(parents, size=2)

            if self.rng.random() < self.mutation_prob:
                poblation_weights.append(self._mutation(self._crossover(parents1, parents2)))
            else:
                poblation_weights.append(self._crossover(parents1, parents2))


        scores = [0 for _ in range(self.n_genoms)]

        self._copy_weights(cars=cars, weights=poblation_weights)

        if self.mutation_power - self.decay <= 0:
            return poblation_weights

        self.mutation_power -= self.decay


        return poblation_weights
