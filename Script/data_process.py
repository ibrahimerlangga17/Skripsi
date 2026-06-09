import pandas as pd
import re
import numpy as np
import model
from utils import create_dir


def centered_mov_avg(window : int|None = None,
                     array : list[int|float]|np.ndarray|None = None,
                     indexMA : int|None = None) -> int|float:
    
    if not isinstance(window, int) or window <= 0:
        raise ValueError("Window must be a positive integer")

    if not isinstance(indexMA, int):
        raise TypeError("index must be integer")

    if array is None:
        raise ValueError('Must insert array')

    if indexMA < 0 or indexMA >= len(array):
        raise IndexError("Index out of bounds")

    if window % 2 == 0:
        even_centeredMA : int|float = 0
        
        for i in range(window):
            even_centeredMA += (1/(2*window))*array[indexMA - i] + (1/(2*window))*array[indexMA - 1 - i]
        
        if even_centeredMA >= 0:
            return even_centeredMA
        else:
            return 0
    else:
        odd_centeredMA = 0
        k = int((window - 1)/2)
        
        for i in range(window):
            odd_centeredMA += (1/window)*array[indexMA - k + i]
        
        if odd_centeredMA >= 0:
            return odd_centeredMA
        else:
            return 0

def read_data(path : str) -> pd.DataFrame:
    
    # type check
    if isinstance(path, str) == False:
        raise TypeError("Argument has wrong data type. Please, insert the file name")
    
    # value heck
    if re.search(r'.+([\\\/])?.+\.xlsx', path) == None:
        raise ValueError('Please insert the correct string.')
    
    dirs = create_dir()
    
    data = pd.read_excel(dirs['data_raw'] / path)
    return data

def cumulative_data(data : pd.DataFrame) -> pd.DataFrame:
    cum_data = data.copy()
    cum_data['Konfirmasi Kumulatif'] = cum_data['Konfirmasi'].cumsum()
    cum_data['Sembuh Kumulatif'] = cum_data['Sembuh'].cumsum()
    cum_data['Meninggal Kumulatif'] = cum_data['Meninggal'].cumsum()
    cum_data['Kasus Aktif'] = cum_data['Konfirmasi Kumulatif'] - cum_data['Sembuh Kumulatif'] - cum_data['Meninggal Kumulatif']
    
    
    # saving to a folder
    path = create_dir()
    cum_data.to_excel(excel_writer = path['data_proc']/'cummulative_format.xlsx',
                      sheet_name = 'cummulative format',
                      index = False)
    
    return cum_data

def clean_data(cum_data : pd.DataFrame,
               model_obj : model.SIRD,
               smooth : bool = True) -> pd.DataFrame:
    
    clean_data = cum_data.copy()
    # array that we want to change
    active_cases = clean_data['Kasus Aktif'].to_numpy()
    
    # moving average for active cases < 0
    if smooth:
        
        # raw dummy for centered moving average
        # don't use the active cases because we need the array before doing moving average
        raw_active = clean_data['Kasus Aktif'].to_numpy()
        
        for i in range(active_cases.shape[0]):
            if active_cases[i] < 0:
                active_cases[i] = centered_mov_avg(window = 7,
                                               array = raw_active,
                                               indexMA = i)
        
        clean_data['Kasus Aktif'] = active_cases
    
    
    clean_data['Rentan'] = np.array([model_obj.population for i in range(len(model_obj.time))]) - clean_data['Kasus Aktif'] - clean_data['Sembuh Kumulatif'] - clean_data['Meninggal Kumulatif']
    clean_data = clean_data.iloc[:, [0,8,7,5,6]]
    
    # saving to folder
    path = create_dir()
    file_name = 'sird_clean_data_smooth.xlsx' if smooth else 'sird_clean_data_raw.xlsx'
    clean_data.to_excel(excel_writer = path['data_proc']/file_name,
                        sheet_name = 'sird_data_clean',
                        index = False)
    
    return clean_data

def clean_normalized_data(clean_data:pd.DataFrame,
                          model_obj : model.SIRD) -> pd.DataFrame:
    
    clean_norm_data : pd.DataFrame = clean_data.copy()
    
    clean_norm_data['normalized_rentan'] = clean_norm_data['Rentan'].to_numpy()/model_obj.population
    clean_norm_data['normalized_active'] = clean_norm_data['Kasus Aktif'].to_numpy()/model_obj.population
    clean_norm_data['normalized_cum_recovered'] = clean_norm_data['Sembuh Kumulatif'].to_numpy()/model_obj.population
    clean_norm_data['normalized_cum_death'] = clean_norm_data['Meninggal Kumulatif'].to_numpy()/model_obj.population
    
    clean_norm_data = clean_norm_data.iloc[:, [0,5,6,7,8]]
    
    # saving to folder
    path = create_dir()
    clean_norm_data.to_excel(excel_writer = path['data_proc']/'normalized_clean_data.xlsx',
                             sheet_name = 'normalized_clean',
                             index = False)
    
    return clean_norm_data