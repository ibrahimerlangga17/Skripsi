import pathlib
import numpy as np
import pandas as pd

def transpose(arr:list[list[float|np.float64]]|np.ndarray) -> list[list[float|np.float64]]:
    
    arr_size : int = len(arr[0])
    
    transposed_arr : list = [[] for _ in range(arr_size)]
    
    for index, tup in enumerate(zip(*arr)):
        transposed_arr[index] = list(tup)
    
    return transposed_arr

def create_dir() -> dict:
    
    # creating directory/folder
    # data, hasil, plot
    
    BASE_DIR : pathlib.Path = pathlib.Path(__file__).resolve().parent.parent
    
    
    folders = {'data_proc': BASE_DIR/ 'Data'/ 'Processed',
               'data_raw': BASE_DIR/ 'Data'/ 'Raw',
               'hasil' : BASE_DIR/ 'Hasil',
               'plot' : BASE_DIR/ 'Plot',
               'metric' : BASE_DIR/ 'Hasil'/ 'Metric',
               'simulation' : BASE_DIR/ 'Hasil'/ 'Simulation',
               'optimization' : BASE_DIR/ 'Hasil'/ 'Optimization'
               }
    
    # exist_ok if we don't want to overwrite the folder that exists when creating folder for the object that we want to save
    for folder in folders.values():
        folder.mkdir(exist_ok = True)    
    
    return folders

def init_pso_to_dataframe(agent_positions : list|np.ndarray,
                          agent_velocity : list|np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    
    parameter_string = [r'β', r'γ', r'δ']
    
    df_x0 = pd.DataFrame(data = agent_positions,
                             columns = parameter_string)
    df_v0 = pd.DataFrame(data = agent_velocity,
                             columns = parameter_string)
    
    dirs = create_dir()
    
    with pd.ExcelWriter(dirs['optimization'] / 'pos_and_velocity.xlsx', engine = 'openpyxl') as writer:
        df_x0.to_excel(writer, sheet_name = "Position", index = False)
        df_v0.to_excel(writer, sheet_name = "Velocity", index = False)
    
    return df_x0, df_v0