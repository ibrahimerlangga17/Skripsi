import numpy as np
import random
import metric
import model
import pandas as pd
from utils import init_pso_to_dataframe

class PSO:
    
    def __init__(self,
                 swarm_size : int|np.int64,
                 iteration : int|np.int64,
                 omega_min : float|np.float64,
                 omega_max : float|np.float64,
                 cognitive : float|np.float64,
                 social : float|np.float64,
                 lower_bound : list|np.ndarray,
                 upper_bound : list|np.ndarray):
        
        self.swarm_size : int|np.int64 = swarm_size
        self.iteration : int|np.int64 = iteration
        self.omega_min : float|np.float64 = omega_min
        self.omega_max : float|np.float64 = omega_max
        self.cognitive : float|np.float64 = cognitive
        self.social : float|np.float64 = social
        self.lower_bound : list|np.ndarray = lower_bound
        self.upper_bound : list|np.ndarray = upper_bound
        self.dimension : int|np.int64 = self._validate_dimension(lower_bound, upper_bound)
        
        # tracing fitness and position
        self.gbest_fitness_hist = []
        self.gbest_pos_hist = []
    
    def _validate_dimension(self,
                            lower_bound : list|np.ndarray,
                            upper_bound : list|np.ndarray) -> int|np.int64:
        
        lb_size : int|np.int64 = len(lower_bound) if isinstance(lower_bound, list) else lower_bound.shape[0]
        ub_size : int|np.int64 = len(upper_bound) if isinstance(upper_bound, list) else upper_bound.shape[0]
        
        if lb_size != ub_size:
            raise ValueError(
                "Lower bound and upper bound must have same dimension"
            )
        
        return lb_size  
    
    def _evaluate_fitness(self,
                         params : list[float|np.float64]|np.ndarray,
                         model : model.SIRD,
                         data : pd.DataFrame,
                         normalize : bool = False) -> float|np.float64:
        
        model.parameter = params
        prediction = model.solve(normalized = normalize)
        fitness = metric.rmse_overall(data, prediction)
        
        return fitness
    
    def _swarm_init(self,
                    seed :int = 3) -> None:
        
        random.seed(seed)
        lower_bound : list|np.ndarray = self.lower_bound
        upper_bound : list|np.ndarray = self.upper_bound
        
        self.position : list|np.ndarray = [[random.uniform(lower_bound[_], upper_bound[_]) for _ in range(self.dimension)] for _ in range(self.swarm_size)]
        self.velocity : list|np.ndarray = [[0.004*random.uniform(lower_bound[_], upper_bound[_]) for _ in range(self.dimension)] for _ in range(self.swarm_size)]
        
        init_pso_to_dataframe(agent_positions = self.position,
                              agent_velocity = self.velocity)
    
    def _pbest_update(self,
                      index : int,
                      model : model.SIRD,
                      data : pd.DataFrame,
                      normalize : bool = False) -> None:
        
        fitness = self._evaluate_fitness(params = self.position[index],
                                         model = model,
                                         data = data,
                                         normalize = normalize)
        
        if fitness < self.pbest_fitness[index]:
            
            self.pbest_fitness[index] = fitness
            self.pbest_pos[index] = self.position[index].copy()
            
    
    def _gbest_update(self):
        
        gbest_index : int|np.int64 = self.pbest_fitness.index(min(self.pbest_fitness)) if isinstance(self.pbest_fitness, list) else np.argmin(self.pbest_fitness)
        self.gbest_pos = self.pbest_pos[gbest_index].copy()
        self.gbest_fitness = self.pbest_fitness[gbest_index]        
    
    def _intialize_best(self,
                        model : model.SIRD,
                        data : pd.DataFrame,
                        normalize : bool = False) -> None:
        
        fitness_each_particle : list = []
        for i in range(0, self.swarm_size):
            
            fitness = self._evaluate_fitness(params = self.position[i],
                                             model = model,
                                             data = data,
                                             normalize = normalize)
            
            fitness_each_particle += [fitness]
        
        self.pbest_pos : list|np.ndarray  = [pos.copy() for pos in self.position]
        self.pbest_fitness : list|np.ndarray = fitness_each_particle.copy()
        
        self._gbest_update()
        
        print(f'fitness terkecil awal : {self.gbest_fitness}')
        print(f'gbest awal : {self.gbest_pos}')
        
    def _update_velocity(self,
                         index : int|np.int64,
                         omega : float|np.float64) -> None:
        
        for d in range(self.dimension):
            
            r_1 : float|np.float64 = random.uniform(0,1)
            r_2 : float|np.float64 = random.uniform(0,1)
            
            cognitive = self.cognitive * r_1 * (self.pbest_pos[index][d] - self.position[index][d])
            social = self.social * r_2 * (self.gbest_pos[d] - self.position[index][d])
            self.velocity[index][d] = omega * self.velocity[index][d] + cognitive + social
    
    def _apply_bound(self,
                     index : int|np.int64,
                     dim : int|np.int64) -> None:
        
        if self.position[index][dim] < self.lower_bound[dim]:
            self.position[index][dim] = self.lower_bound[dim]
        
        if self.position[index][dim] > self.upper_bound[dim]:
            self.position[index][dim] = self.upper_bound[dim]
    
    def _update_position(self,
                         index : int|np.int64) -> None:
        
        for d in range(self.dimension):
            
            self.position[index][d] += self.velocity[index][d]
            self._apply_bound(index, d)
    
    def _tracing(self):
        
        self.gbest_fitness_hist += [self.gbest_fitness]
        
        self.gbest_pos_hist += [self.gbest_pos.copy()]
            
    def fit(self,
            model : model.SIRD,
            data : pd.DataFrame,
            normalize : bool = False,
            seed : int = 3):
        
        # initialization
        self._swarm_init(seed = seed)
        
        self._intialize_best(model = model,
                             data = data,
                             normalize = normalize)
        
        # main loop
        for t in range(self.iteration):
            
            omega = self.omega_max - t*(self.omega_max - self.omega_min)/self.iteration

            for i in range(self.swarm_size):
                
                self._update_velocity(index = i,
                                      omega = omega)
                
                self._update_position(index = i)
                
                self._pbest_update(index = i,
                                   model = model,
                                   data = data,
                                   normalize = normalize)
            
            self._gbest_update()
            
            self._tracing()
            print(f"Gbest fitness iterasi ke - {t} : {self.gbest_fitness}")
            print(f"Gbest position : {self.gbest_pos}")
        
        return self.gbest_pos, self.gbest_fitness