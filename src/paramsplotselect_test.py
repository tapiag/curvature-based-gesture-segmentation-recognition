"""
This document contains the code relative to an intermediate step from Section 3.2.1 to 3.2.2 of the articLe: G. Tapia and A. Colome, "Gesture Segmentation and Recognition of Robotic Trajectories"
"""

import sys
import numpy as np
import pandas as pd
from os import listdir
from os.path import isfile, isdir, join
import copy

from functions import *

# Printing options setting
np.set_printoptions(suppress=True, precision=4)
np.set_printoptions(linewidth=np.inf)


def main_paramsplotselect_test(folder_name_="",filename_="", show=""):
    """
    This function plots example 3D plots of sub-gestures parameters and extract, nromalize and save final paramaters that will
    be used on further steps.

    Parameters:
    - folder_name_ (str or list): The path(s) to the date directories containing data files, or 'ALL' for all directories.
    If not provided, file paths must be introduced manually inside the function
    - filename_ (str or list): The name(s) of the file(s) to be processed, or 'ALL' for all files.
    If not provided, file paths must be introduced manually inside the function
    - show (bool): If True, displays plots. Default is False.

    Returns:
    -  Matrix_Names.csv (CSV): labels of each sub-gesture (Matrix_Params.csv row)
    -  Matrix_Params.csv (CSV): matrix with parameters of each sub-gesture

    The function loads paramaters lists of provided path and generates some example 3D plots. Then, desirable paramaters
    for clusterization are extracted, nromalized and saved to two CSV files that collect the labels and the parameters of each sub-gesture.

    Notes:
    Loading:
    - Parameters data: list of all sub-gestures parameters.

    Saving:
    - Matrix_Names.csv and Matrix_Params.csv are also saved to the specified path.

    """

    print('paramsplotselect_test: started')

    # DEFINITION OF FILE PATHS
    if folder_name_=="" and filename_=="":
        folder_names=['23-10-09','23-11-07','23-11-15','23-12-22','24-01-17','24-02-29']
        # folder_names=['letters']
        # folder_names=['24-01-17']
        # folder_names='ALL'
        # if folder_names=='ALL':
        #     mypath_dirs="../data/"
        #     folder_names = [f for f in listdir(mypath_dirs) if isdir(join(mypath_dirs, f))]
        # folder_names=folder_names[:-1]
        # print('folder_names',folder_names)

        filenames='ALL'
        # filenames=['CartesianQ0_spline.txt','CartesianQ1_spline.txt','CartesianQ2_spline.txt']

        folder_names_=copy.copy(folder_names)
        filenames_=copy.copy(filenames)

        # folder_names = sys.argv[1]
        # filenames = sys.argv[2]


    else:
        folder_names=copy.copy(folder_name_)
        filenames=copy.copy(filename_)

    # DEFINITION OF SOME EXAMPLE PLOTS
    # GENERAL PLOTS
    DOF=3

    if DOF==2:
        Matrix_Params=np.empty((0, 7))
    else:
        Matrix_Params=np.empty((0, 13))
    Matrix_Names=np.empty((0, 1))
    c=0
    colors = ['r', 'g', 'b', 'c', 'm', 'y', 'k']

    # SIZE + SHAPE PLOT
    name1='Size Plot'
    fig1 = plt.figure(name1)
    ax1 = fig1.add_subplot(111, projection='3d')

    ax1.set_xlabel('Lx')
    ax1.set_ylabel('Ly')
    ax1.set_zlabel('Lz')
    ax1.set_box_aspect([10,10,10])

    # SIZE PLOT
    name2='Size and Shape Plot'
    fig2 = plt.figure(name2)
    ax2 = fig2.add_subplot(111, projection='3d')

    ax2.set_xlabel('Lx')
    ax2.set_ylabel('Ly')
    ax2.set_zlabel('Mxy')
    ax2.set_box_aspect([1,1,1])

    # ORIENTATION PLOT
    name3='Orientation Plot'
    fig3 = plt.figure(name3)
    ax3 = fig3.add_subplot(111, projection='3d')

    ax3.set_xlabel('roll (x)')
    ax3.set_ylabel('Mxy')
    ax3.set_zlabel('Ax')
    ax3.set_box_aspect([1,1,1])


    # GENERAL PARAMETERS DEFINITION----------------------------------------------
    for c,folder_name in enumerate(folder_names):
        print('folder_num',c)
        color = colors[c]
        i=0
        if filenames_=='ALL':
            mypath_files="../data/"+folder_name+"/params/"
            filenames = np.sort([f for f in listdir(mypath_files) if isfile(join(mypath_files, f))])
        else:
            pass
        print('folder_name', folder_name)
        print('filenames', filenames)

        for i,filename in enumerate(filenames):
            print('i:',i)
            file_path="../data/"+folder_name+"/params/"+filename
            Params_Total=load_lists_from_file(file_path)[0]
            Params_Matrix2_general=Params_Total[0]
            Params_Matrix2_segments=Params_Total[1]

            general_transformations=False
            if general_transformations:

                # DEFINITION OF GENERAL VARIABLES
                Ttotal=np.array(Params_Matrix2_general[0])
                euler_Rbasetotal=np.array(Params_Matrix2_general[1])
                Rbasetotal=eulerangles_to_Rmatrix(euler_Rbasetotal)

                L_total_array=Params_Matrix2_general[2]

                ax1.scatter(L_total_array[0], L_total_array[1], L_total_array[2], color=color, label='Trajectory'+ str(folder_name)+str(filename))
                ax1.text(L_total_array[0], L_total_array[1], L_total_array[2],str(filename))

                Ti=Ttotal

            for i_param, Params_Matrix2_i in enumerate(Params_Matrix2_segments):

                # DEFINITION OF SEGMENT VARIABLES
                if DOF==2:
                    Tx=Params_Matrix2_i[0]
                    Ty=Params_Matrix2_i[1]

                    Theta=Params_Matrix2_i[2]
                    # Rbasei=eulerangles_to_Rmatrix(euler_Rbasei)
                    # Theta=euler_Rbasei * (np.pi / 180) # to convert the angle to degrees
                    Theta=Theta
                    Lx=Params_Matrix2_i[3]
                    Ly=Params_Matrix2_i[4]
                    Lz=0
                    Mxy=Params_Matrix2_i[5]
                    Axy=Params_Matrix2_i[-1]
                    L_array=np.array([Lx, Ly, Lz])
                else:
                    Tx=Params_Matrix2_i[0]
                    Ty=Params_Matrix2_i[1]
                    Tz=Params_Matrix2_i[2]
                    euler1=Params_Matrix2_i[3]
                    Theta=euler1
                    euler2=Params_Matrix2_i[4]
                    euler3=Params_Matrix2_i[5]
                    # # Rbasei=eulerangles_to_Rmatrix(euler_Rbasei)
                    Lx=Params_Matrix2_i[6]
                    Ly=Params_Matrix2_i[7]
                    Lz=Params_Matrix2_i[8]
                    Mxy=Params_Matrix2_i[9]
                    Mxz=Params_Matrix2_i[10]
                    Axy=Params_Matrix2_i[11]
                    Axz=Params_Matrix2_i[12]
                    L_array=np.array([Lx, Ly, Lz])

                Label= str(filename[:-4])+'S'+str(i_param)

                # SIZE + SHAPE PLOT
                ax1.scatter(Lx, Ly, Lz, color=color, label=str(folder_name)+str(filename[:-4])+' S'+str(i_param))
                ax1.text(Lx, Ly, Lz,str(str(filename[:-4])+' S'+str(i_param)))

                # SIZE PLOT
                LandM_array=np.array([Lx, Ly, Mxy])
                ax2.scatter(Lx, Ly, Mxy, color=color, label=str(folder_name)+str(filename[:-4])+' S'+str(i_param))
                ax2.text(Lx, Ly, Mxy,str(str(filename[:-4])+' S'+str(i_param)))

                # ORIENTATION PLOT
                Orientation_array=Theta
                ax3.scatter(Theta,Mxy, Axy, color=color, label=str(folder_name)+str(filename[:-4])+' S'+str(i_param))
                ax3.text(Theta,Mxy, Axy,str(str(filename[:-4])+' S'+str(i_param)))

                # DEFINITION OF LABELS AND NAMES MATRICES
                if DOF==2:
                    New_Params=np.array([Tx,Ty,Theta,Lx,Ly,Mxy,Axy])
                else:
                    New_Params=np.array([Tx,Ty,Tz,euler1,euler2,euler3,Lx,Ly,Lz,Mxy,Mxz,Axy,Axz])
                Matrix_Params=np.vstack([Matrix_Params, New_Params])

                New_Labels=np.array([Label])
                Matrix_Names=np.vstack([Matrix_Names, New_Labels])

        c=c+1
        filenames=filename_

    ax1.legend(loc='upper right',bbox_to_anchor=(-0.01, 0.9))
    ax2.legend(loc='upper right',bbox_to_anchor=(-0.01, 0.9))
    ax3.legend(loc='upper right',bbox_to_anchor=(-0.01, 0.9))

    plt.show()

    # OVERALL NORMALIZATION
    normalization=True
    if normalization:
        for col_i in range(0,Matrix_Params.shape[1]):
            # Matrix_Params[:,col_i]=normalize_by_meanandvariance(Matrix_Params[:,col_i],min_in_zero=True)*100
            Matrix_Params[:,col_i]=normalize_by_max(Matrix_Params[:,col_i]).T

    print('paramsplotselect_test: finished\n-')

    # SAVING
    file_path_1="../data/Matrix_Params.csv"
    file_path_2="../data/Matrix_Names.csv"

    np.savetxt(file_path_1, Matrix_Params, delimiter=',')
    np.savetxt(file_path_2, Matrix_Names, delimiter=',', fmt='%s')

    return Matrix_Names, Matrix_Params

if __name__ == "__main__":
    main_paramsplotselect_test()
