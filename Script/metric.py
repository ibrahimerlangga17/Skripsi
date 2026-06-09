import numpy as np
import pandas as pd
from utils import transpose, create_dir
import data_process
import model


def mean(input_array : list[float|np.float64]|np.ndarray|pd.Series) -> float|np.float64:
    # check
    if not isinstance(input_array, (list, np.ndarray, pd.Series)):
        raise TypeError('Need np.ndarray, list, or pd.Series object')
    
    array = np.asarray(input_array)
    
    size : int|np.int64 = array.shape[0]
    sum : float|np.float64 = array.sum()
    
    average : float|np.float64 = sum/size
    
    return average

def rmse(data_val : list[float|np.float64]|pd.Series|np.ndarray,
         simul_val : list[float|np.float64]|pd.Series|np.ndarray) -> float|np.float64:
    
    true_val : np.ndarray = np.asarray(data_val)
    pred_val : np.ndarray = np.asarray(simul_val)
    
    # checker
    if true_val.shape != pred_val.shape:
        raise ValueError("Insert arrays with the same shape")
    
    diff_array : np.ndarray = (true_val - pred_val) ** 2
    mean_sum : float|np.float64 = mean(diff_array)
    sqrt_sum : float|np.float64 = mean_sum ** (0.5)
    
    return sqrt_sum

def rmse_array(data_val_arr : list|pd.DataFrame|np.ndarray,
               simul_val_arr : list|pd.DataFrame|np.ndarray) -> list[float|np.float64]:
    
    # to np.array
    # it will be easier changing true_val to array rather than changing it to list since true_val actually comes from dataframe 
    true_val : np.ndarray = data_val_arr.iloc[:,1:].to_numpy() if isinstance(data_val_arr, pd.DataFrame) else np.asarray(data_val_arr)
    pred_val : np.ndarray = np.asarray(simul_val_arr)
    
    # to list
    # it's ok to not use true_val_list[:] because these two lines are on the same scope
    # true and pred starting from index one since the first element is just the same between rk4 sol and data val
    true_val_list = true_val[1:]
    true_val_list = [list(true_val_list[_]) for _ in range(true_val_list.shape[0])]
    
    pred_val_list = pred_val[1:]
    pred_val_list = [list(pred_val_list[_]) for _ in range(pred_val_list.shape[0])]
    
    transposed_true : list[list[float|np.float64]] = transpose(true_val_list)
    transposed_pred : list[list[float|np.float64]] = transpose(pred_val_list)
    
    compartment_rmse_list : list[float|np.float64] = []
    
    for (a,b) in zip(transposed_true, transposed_pred):
        compartment_rmse : float|np.float64 = rmse(a,b)
        compartment_rmse_list += [compartment_rmse]
    
    return compartment_rmse_list  

def rmse_overall(data_val_arr : list|pd.DataFrame|np.ndarray,
                 simul_val_arr : list|pd.DataFrame|np.ndarray) -> float|np.float64:
    
    compartment_rmse : list[float|np.float64] = rmse_array(data_val_arr, simul_val_arr)
    
    squarred_compartment_rmse = np.array(compartment_rmse)**2
    
    mean_rmse_all : float|np.float64 = mean(squarred_compartment_rmse)
    squarred_mean : float|np.float64 = mean_rmse_all**(0.5)
    
    return squarred_mean

def relative_error(data_val : list[float|np.float64]|pd.Series|np.ndarray,
                   simul_val : list[float|np.float64]|pd.Series|np.ndarray,
                   model : model.SIRD,
                   percentage : bool = False,
                   normalize : bool = False) -> list[float|np.float64]|np.ndarray:
    
    epsilon : float|np.float64 = 1/model.population if normalize else 1
    
    true_val : np.ndarray = np.asarray(data_val)
    pred_val : np.ndarray = np.asarray(simul_val)
    
    denominator : np.ndarray = np.where(true_val == 0, np.abs(true_val) + epsilon, np.abs(true_val))
    
    relative_abs_array : list[float|np.float64]|np.ndarray = np.abs(true_val - pred_val) / denominator
    
    if percentage:
        relative_abs_array : list[float|np.float64]|np.ndarray = np.round(relative_abs_array * 100, 2).tolist()
    else:
        relative_abs_array : list[float|np.float64]|np.ndarray = relative_abs_array.tolist()
    
    return relative_abs_array

def relative_error_dataframe(clean_data : pd.DataFrame,
                             simul_val : list[list[float|np.float64]] |pd.DataFrame|np.ndarray,
                             model : model.SIRD,
                             name : str = 'main',
                             percentage : bool = False,
                             normalize : bool = False) -> pd.DataFrame:
    
    true_dataframe : np.ndarray = clean_data.iloc[:, 1:].to_numpy()
    pred_dataframe : np.ndarray = simul_val.to_numpy() if isinstance(simul_val, pd.DataFrame) else np.asarray(simul_val)
    
    true_nested_list : list[list[float|np.float64]] = [list(true_dataframe[_]) for _ in range(1, pred_dataframe.shape[0])]
    pred_nested_list : list[list[float|np.float64]] = [list(pred_dataframe[_]) for _ in range(1, pred_dataframe.shape[0])]
    
    transposed_true_nested_list : list[list] = transpose(true_nested_list)
    transposed_pred_nested_list : list[list] = transpose(pred_nested_list)
    
    relative_error_nested_array = np.zeros((len(transposed_true_nested_list),len(true_nested_list)))
    
    for i in range(len(transposed_true_nested_list)):
        if percentage:
            relative_error_nested_array[i] = relative_error(transposed_true_nested_list[i],
                                                            transposed_pred_nested_list[i],
                                                            model,
                                                            percentage,
                                                            normalize)
        else:
            relative_error_nested_array[i] = relative_error(transposed_true_nested_list[i],
                                                            transposed_pred_nested_list[i],
                                                            model = model,
                                                            normalize = normalize,)
    
    column_name = ['Relative Error S',
                   'Relative Error I',
                   'Relative Error R',
                   'Relative Error D']
    
    column_name_percentage = ['Relative Error S (%)',
                              'Relative Error I (%)',
                              'Relative Error R (%)',
                              'Relative Error D (%)']
    
    
    # change back to 364 x 4 format before making dataframe
    relative_error_nested_array = transpose(relative_error_nested_array)
    
    dataframe = pd.DataFrame(data = relative_error_nested_array,
                             columns = column_name_percentage if percentage else column_name)
    
    path = create_dir()
    file_name = name + '_' + 'percentage_relative_eror.xlsx' if percentage else name + '_' + 'relative_error.xlsx'
    sheet_name = 'percentage_relative_eror' if percentage else 'relative_error'
    
    dataframe.to_excel(excel_writer = path['metric'] / file_name,
                       sheet_name = sheet_name)
    
    return dataframe

def mape(data_val : list[float|np.float64]|pd.Series|np.ndarray,
         simul_val : list[float|np.float64]|pd.Series|np.ndarray,
         model : model.SIRD,
         percentage : bool = False,
         normalize : bool = False) -> float|np.float64:
    
    re : list[float|np.float64]|np.ndarray = relative_error(data_val =  data_val,
                                                            simul_val = simul_val,
                                                            model = model,
                                                            percentage = percentage,
                                                            normalize = normalize)
    
    mean_relative = np.round(mean(re), 2)
    
    return mean_relative

def mape_array(data_val_arr : list|pd.DataFrame|np.ndarray,
               simul_val_arr : list|pd.DataFrame|np.ndarray,
               model : model.SIRD,
               percentage : bool = False,
               normalize : bool = False) : #-> list[float|np.float64]):
    
    true_val : np.ndarray = data_val_arr.iloc[:,1:].to_numpy() if isinstance(data_val_arr, pd.DataFrame) else np.asarray(data_val_arr)
    pred_val : np.ndarray = np.asarray(simul_val_arr)

    true_val_list = true_val[1:]
    true_val_list = [list(true_val_list[_]) for _ in range(true_val_list.shape[0])]
    
    pred_val_list = pred_val[1:]
    pred_val_list = [list(pred_val_list[_]) for _ in range(pred_val_list.shape[0])]
    
    transposed_true : list[list[float|np.float64]] = transpose(true_val_list)
    transposed_pred : list[list[float|np.float64]] = transpose(pred_val_list)
    
    compartment_mape_list : list[float|np.float64] = []
    for (a,b) in zip(transposed_true, transposed_pred):
        
        compartment_mape : float|np.float64 = mape(data_val = a,
                                                   simul_val = b,
                                                   model = model,
                                                   percentage = percentage,
                                                   normalize = normalize)
        
        compartment_mape_list += [compartment_mape]
    
    return compartment_mape_list