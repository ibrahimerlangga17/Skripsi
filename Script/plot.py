import numpy as np
import pandas as pd
from model import SIRD
from optimizer import PSO
import matplotlib
import matplotlib.figure
import matplotlib.axes
import matplotlib.pyplot as plt
from utils import create_dir, transpose

def plot_raw_data(data : pd.DataFrame,
                  time : list[float|np.float64]|np.ndarray) -> tuple[matplotlib.figure.Figure, np.ndarray]:
    
    population_name : list = ['Konfirmasi Sakit', 'Konfirmasi Sembuh', 'Konfirmasi Meninggal']
    color : list = ['#8b5370ad', '#2f52b5ad', '#41777dc4']
    dirs : dict = create_dir()
    
    with plt.rc_context({'figure.titlesize' : 20,
                         'axes.titlesize': 20,
                         'axes.labelsize': 20,
                         'xtick.labelsize': 14,
                         'ytick.labelsize': 14,
                         'font.family' : 'Times New Roman',
                         'font.weight' : 'medium'}):
        
        fig, axes = plt.subplots(nrows = 1,
                               ncols = 3,
                               figsize = (12,4),
                               dpi = 1200,
                               constrained_layout = True)
        for i in range(0,3):
            axes[i].plot(time,
                         data.iloc[:, i+1],
                         color = color[i])
            axes[i].set_ylabel(population_name[i])
            axes[i].set_xlabel('Hari')
            axes[i].grid(True,
                         linestyle = '--',
                         alpha = 0.5)
    
        #fig.tight_layout(rect=(0, 0.03, 1, 0.96))
        fig.suptitle('Plot Data Kemenkes')
        fig.savefig(fname = dirs['plot'] / "kemenkes_raw_data.svg",
                    transparent = True)
        fig.show()
    
    return (fig,axes)

def plot_processed_data(clean_data : pd.DataFrame,
                        time : list[float|np.float64]|np.ndarray) -> tuple[matplotlib.figure.Figure, np.ndarray]:
    
    color_array : list = ["#4287f5", "#42d7f5", "#62bd98", "#afd966"]
    dirs : dict = create_dir()
    
    with plt.rc_context({'figure.titlesize' : 20,
                         'axes.titlesize': 20,
                         'axes.labelsize': 20,
                         'xtick.labelsize': 14,
                         'ytick.labelsize': 14,
                         'font.family' : 'Times New Roman',
                         'font.weight' : 'medium'}):
        
        fig, axes = plt.subplots(nrows = 2,
                                 ncols = 2,
                                 figsize = (12,6),
                                 sharex = True,
                                 dpi = 1200)
        ax_flat = axes.flatten()
        for i in range(len(color_array)):
            ax_flat[i].plot(time,
                            clean_data[clean_data.columns[i+1]], # can use iloc or this
                            color = color_array[i])
            ax_flat[i].set_title(clean_data.columns[i+1])
            ax_flat[i].set_ylabel("Populasi")
            ax_flat[i].set_xlabel("Hari")
            ax_flat[i].grid(True,
                            linestyle = '--',
                            alpha = 0.5)
        
        fig.suptitle("Plot Data Setelah Prapemrosesan")
        fig.tight_layout()
        fig.savefig(fname  = dirs['plot'] / "prapemrosesan.svg",
                    transparent = True)
        fig.show()
    
    return (fig, axes)

def plot_scenario(model_stable : SIRD,
                  model_unstable : SIRD,
                  normalized : bool =  False) -> list[tuple[matplotlib.figure.Figure, np.ndarray]]:
    
    time : list[int|float]|np.ndarray = model_stable.time
    
    transposed_sol_1 : list = transpose(model_stable.solve(normalized = normalized))
    transposed_sol_2 : list = transpose(model_unstable.solve(normalized = normalized))
    
    color_array : list = ["#4287f5", "#42d7f5", "#62bd98", "#afd966"]
    title_compartment : list = ["Susceptible", "Infected", "Recovered", "Death"]
    
    dirs : dict = create_dir()
    
    plot_list : list[tuple[matplotlib.figure.Figure, np.ndarray]] = []
    
    with plt.rc_context({'figure.titlesize' : 20,
                         'axes.titlesize': 20,
                         'axes.labelsize': 20,
                         'xtick.labelsize': 14,
                         'ytick.labelsize': 14,
                         'font.family' : 'Times New Roman',
                         'font.weight' : 'medium'}):
        
        for i in range(4):
            
            fig, axes = plt.subplots(nrows = 1,
                                     ncols = 2,
                                     figsize = (11,5),
                                     dpi = 1200)
            
            axes[0].plot(time,
                         transposed_sol_1[i],
                         color = color_array[i])
            axes[0].set_xlabel("Hari")
            axes[0].set_ylabel("Populasi")
            axes[0].set_title(f"{title_compartment[i]}" + r" $\mathcal{R}_0 < 1$",
                              y = 1)
            axes[0].grid(True,
                         linestyle = '--',
                         alpha = 0.5)
            
            axes[1].plot(time,
                         transposed_sol_2[i],
                         color = color_array[i])
            axes[1].set_xlabel("Hari")
            axes[1].set_ylabel("Populasi")
            axes[1].set_title(f"{title_compartment[i]}" + r" $\mathcal{R}_0 > 1$",
                              y = 1)
            axes[1].grid(True,
                         linestyle = '--',
                         alpha = 0.5)
            
            fig.tight_layout()
            fig.savefig(fname = dirs['simulation'] / f"{title_compartment[i]}_scenario.svg",
                        transparent = True)
            fig.show()
            
            plot_list += [(fig, axes)]
    
    return plot_list

def plot_pso_convergence(optimizer_object : PSO) -> tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]:
    
    gbest_each_iter : np.ndarray = np.array(optimizer_object.gbest_fitness_hist)
    iter : np.ndarray = np.linspace(1, optimizer_object.iteration, optimizer_object.iteration)
    
    dirs : dict = create_dir()
    
    with plt.rc_context({'figure.titlesize' : 20,
                         'axes.titlesize': 20,
                         'axes.labelsize': 20,
                         'xtick.labelsize': 14,
                         'ytick.labelsize': 14,
                         'font.family' : 'Times New Roman',
                         'font.weight' : 'medium'}):
        
        fig = plt.figure(figsize = (10, 6),
                         dpi = 1200)
        
        ax = plt.subplot(111)
    
        ax.plot(iter,
                gbest_each_iter,
                color = "#34ebbd")
        ax.set_xlabel("Iterasi")
        ax.set_ylabel("RMSE Overall")
        ax.grid(True,
                linestyle = '--',
                alpha = 0.5)
        ax.set_title("RMSE Overall Selama Iterasi",
                     y = 1)
        
        fig.tight_layout()
        fig.savefig(fname = dirs['plot'] / f"pso_convergence.svg",
                    transparent = True)
        fig.show()
    
    return fig, ax

def plot_relative_error(rel_error_data : pd.DataFrame,
                        section : str = 'optimization') -> tuple[matplotlib.figure.Figure, np.ndarray]:
    
    color : list = ['#215157', '#01a7fc', '#5b5c28', '#c24b2c']
    
    with plt.rc_context({'figure.titlesize' : 20,
                         'axes.titlesize': 20,
                         'axes.labelsize': 20,
                         'xtick.labelsize': 14,
                         'ytick.labelsize': 14,
                         'font.family' : 'Times New Roman',
                         'font.weight' : 'medium'}):
        
        fig, axes = plt.subplots(nrows = 2,
                                 ncols = 2,
                                 figsize = (12, 8),
                                 dpi = 1200)
        
        dirs : dict = create_dir()
        
        ax_flat = axes.flatten()
        
        for i, name in enumerate(rel_error_data.columns):
            
            ax_flat[i].plot(rel_error_data.iloc[:, i],
                            color = color[i])
            ax_flat[i].set_ylabel("Relatif Eror")
            ax_flat[i].set_xlabel("Waktu")
            ax_flat[i].grid(True,
                            linestyle = '--',
                            alpha = 0.5)
            ax_flat[i].set_title(name,
                                 loc = 'left',
                                 fontsize = 18)
        
        
        if section == 'optimization':
            fig.suptitle("Relative Eror Hasil Simulasi Parameter PSO Terhadap Data")
        
        if section == 'unstable':
            fig.suptitle(r"Relatif Eror Hasil Simulasi $R_0 > 1$ terhadap Data")
        
        if section == 'stable':
            fig.suptitle(r"Relatif Eror Hasil Simulasi $R_0 < 1$ terhadap Data")
        
        fig.tight_layout()
        fig.savefig(fname  = dirs['plot'] / f"relative_eror_{section}.svg",
                    transparent = True)
        fig.show()
    
    return fig, axes

def plot_model(model_obj : SIRD,
               normalized : bool = False,
               optimization : bool = True) -> list[tuple]:
    
    transposed_sol : list[list[float|np.float64]] = transpose(model_obj.solve(normalized=normalized))
    plot_list : list[tuple] = []
    color : list[str] = ['#58727c', '#08415d', '#395481', '#2c5267']
    title : list [str] = ['Susceptible', 'Infected', 'Recovered', 'Death']
    title_2 : list[str] = [r'Susceptible $R_0 > 1$', r'Infected $R_0 > 1$', r'Recovered $R_0 > 1$', r'Death $R_0 > 1$']
    dirs : dict = create_dir()
    
    with plt.rc_context({'figure.titlesize' : 20,
                         'axes.titlesize': 20,
                         'axes.labelsize': 20,
                         'xtick.labelsize': 14,
                         'ytick.labelsize': 14,
                         'font.family' : 'Times New Roman',
                         'font.weight' : 'medium'}):
        
        for i in range(len(transposed_sol) - 2):
            
            fig = plt.figure(figsize = (10, 6),
                             dpi = 1200)
            
            ax = plt.subplot(111)
            
            ax.plot(model_obj.time,
                    transposed_sol[i],
                    color = color[i])
            ax.set_xlabel("Hari")
            ax.set_ylabel("Populasi")
            ax.grid(True,
                    linestyle = '--',
                    alpha = 0.5)
            ax.set_title(title[i] if optimization else title_2[i],
                         y = 1)
            
            fig.tight_layout()
            
            if optimization:
                fig.savefig(fname  = dirs['simulation'] / f"{title[i]}.svg",
                            transparent = True)
            else:
                fig.savefig(fname  = dirs['simulation'] / f"{title[i]}_r0.svg",
                            transparent = True)
            
            fig.show()
            
            
            plot_list += [(fig, ax)]
        
        fig, axes = plt.subplots(nrows = 1,
                                 ncols = 2,
                                 figsize = (11,6))
        
        for i in range(len(transposed_sol) - 2):
            
            axes[i].plot(model_obj.time,
                         transposed_sol[i+2],
                         color = color[i+2])
            axes[i].set_xlabel("Hari")
            axes[i].set_ylabel("Populasi")
            axes[i].grid(True,
                         linestyle = '--',
                         alpha = 0.5)
            axes[i].set_title(title[i+2] if optimization else title_2[i+2],
                              y = 1)
            
        fig.tight_layout()
        fig.savefig(fname  = dirs['simulation'] / f"Recovered and Death.svg",
                    transparent = True)
        fig.show()
        
        plot_list += [(fig, axes)]
        
        return plot_list