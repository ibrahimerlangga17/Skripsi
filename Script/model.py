import numpy as np

class SIRD:
    
    def __init__(self,
                 I : int|float|np.int64|np.float64,
                 R : int|float|np.int64|np.float64,
                 D : int|float|np.int64|np.float64,
                 N : int|float|np.int64|np.float64,
                 time_array : list[int|float]|np.ndarray,
                 beta : float|np.float64 = 0,
                 gamma : float|np.float64 = 0,
                 delta : float|np.float64 = 0):
        
        self.population : int|float|np.int64|np.float64 = N
        self.init_infected : int|float|np.int64|np.float64 = I
        self.init_recovered : int|float|np.int64|np.float64 = R
        self.init_death : int|float|np.int64|np.float64 = D
        
        self._validate_init_val(I,R,D,N)
        
        self.init_susceptible : int|float|np.int64|np.float64 = N - (I + R + D)
        self.init_val_list : list[int|float|np.int64|np.float64] = [self.init_susceptible, self.init_infected, self.init_recovered, self.init_death]
        self.time : list[int|float]|np.ndarray  = self._validate_time(time_array)
        # self.__beta : float = beta
        # self.__gamma : float = gamma
        # self.__delta : float = delta
        self.__param : list[float|np.float64]|np.ndarray = [beta, gamma, delta]
    
    @property
    def parameter(self) -> list[float|np.float64]|np.ndarray:
        return self.__param
    
    @parameter.setter
    def parameter(self,
                  params : list[float|np.float64]|np.ndarray):
        
        beta, gamma, delta = params
        
        # parameter-setting validation
        if beta < 0 or gamma < 0 or delta < 0:
            raise ValueError("Model parameters must not be negative.")
        
        self.__param = params
    
    # helper method for this class
    # internal use only (encapsulate)
    # validation of inputs
    def _validate_init_val(self,
                           I : int|float|np.int64|np.float64,
                           R : int|float|np.int64|np.float64,
                           D : int|float|np.int64|np.float64,
                           N : int|float|np.int64|np.float64):
        
        if any(x is None for x in [I,R,D,N]):
            raise ValueError("None value given for the initial condition")
        
        if any(x < 0 for x in [I,R,D,N]):
            raise ValueError("Initial values must be nonnegative")
        
        S = N - (I + R +D)
        
        if S < 0:
            raise ValueError("Population inconsistency")
    
    def _validate_time(self,
                       time_array:list[int|float]|np.ndarray):
        # validation of time array
        
        # none
        if time_array is None:
            raise ValueError("Insert the time array.")
        
        # if there is none entry in the array
        if any(t is None for t in time_array):
            raise ValueError("None entry detected.")
        
        # size checking
        size = len(time_array) if isinstance(time_array, list) else time_array.shape[0]
        if size < 2:
            raise ValueError("Time array must contain at least 2 values")
        
        # monotonically decreasing
        if np.any(np.diff(time_array if isinstance(time_array, np.ndarray) else np.asarray(time_array)) <= 0):
            raise ValueError("Insert monotonically increasing time.")
        
        return time_array
    
    # pure differential equation function dx/dt = f(t,x)
    def model(self,
              t : int|float|np.int64|np.float64,
              X : list[int|float|np.int64|np.float64]|np.ndarray,
              ) -> list[float|np.float64]:
        
        beta, gamma, delta = self.parameter
        
        S,I,R,D = X
        
        dSdt : float|np.float64 = (-beta * S * I)/self.population
        dIdt : float|np.float64 = -dSdt - gamma * I - delta * I
        dRdt : float|np.float64 = gamma * I
        dDdt : float|np.float64 = delta * I
        dXdt : list[float|np.float64] = [dSdt, dIdt, dRdt, dDdt]
        
        return dXdt
    
    # checking is in here since we want to generate numerical solution
    def solve(self,
              normalized : bool = False) -> list[list[float|np.float64]]:
        
        n : int|np.int64 = len(self.time)
                
        y : list[list]|np.ndarray = [self.init_val_list] + [[] for _ in range(n-1)]
        
        
        for i in range(1,n):
            
            delta_t :int|float = self.time[i] - self.time[i-1]
            
            k1 = self.model(self.time[i-1], y[i-1])
            k2 = self.model(self.time[i-1] + delta_t/2, [y_val + 0.5*delta_t*k_val for y_val, k_val in zip(y[i-1], k1)])
            k3 = self.model(self.time[i-1] + delta_t/2, [y_val + 0.5*delta_t*k_val for y_val, k_val in zip(y[i-1], k2)])
            k4 = self.model(self.time[i-1] + delta_t, [y_val + delta_t*k_val for y_val, k_val in zip(y[i-1], k3)])
            y[i] = [y_val + (delta_t/6)*(k1_val + 2*k2_val + 2*k3_val + k4_val) for y_val, k1_val, k2_val, k3_val, k4_val in zip(y[i-1], k1, k2, k3, k4)]
        
        if normalized == True:
            y = np.array(y)
            y_normalized  = y/self.population
            y = [list(y_normalized[_]) for _ in range(y_normalized.shape[0])]
        
        return y