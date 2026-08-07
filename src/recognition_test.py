"""
This document contains the code relative to Section "3.2.1 FEATURE TRANSFORMATION" of the article: G. Tapia and A. Colome, "Gesture Segmentation and Recognition of Robotic Trajectories"
"""

import sys
import numpy as np

from functions import *

# Printing options setting
np.set_printoptions(suppress=True, precision=4)
np.set_printoptions(linewidth=np.inf)

def main_recognition_test(folder_name_="",filename_="", show=""):
    """
    This fuction converts every segmented trajectory (sub-gesture) into a vector that includes multiple crucial parameters.

    Parameters:
    - folder_name_ (str): Path to the directory containing data files. If not provided, it defaults to command line arguments.
    - filename_ (str): Name of the file to be processed. If not provided, it defaults to command line arguments.
    - show (bool): If True, displays plots. Default is False.

    Returns:
    - Params_Total (list): list of two lists. The first is a list of general paramaters (first list). The second is a list
    of all sub-gestures parameters (second list).

    The function loads trajectory and indices data from the specified file and segments it with the provided indices.
    Fo reach segment, the paramaters defined are extracted and appended to a list. The parameters collected are:
    translation (Tx, Ty, Tz), rotation angles (phi, theta, psi), trajectory lengths (Lx, Ly, Lz), the x-value at which
    the largest peak Ly is located (Mxy), the x-value at which the largest peak Lz is located (Mxz), the area created
    by the trajectory in the xy-plane (Axy) and the area created by the trajectory in the xz-plane (Axz). Obtaining:
    [Tx, Ty, Tz, phi, theta, psi, Lx, Ly, Lz, Mxy, Mxz, Axy, Axz].
    A list of all sub-gestures parameters lists is finally saved on a text file. list of general paramaters (first list) and list of all sub-gestures parameters (second list).

    Notes:
    Loading:
    - Trajectory data: sequence of data points.
    - Indices data: sequence of final segmentation indices

    Saving:
    -  Params_Total is also saved on a text file with the same filename to "params" folder
    """
    # DEFINITION OF FILE PATHS
    if folder_name_=="" and filename_=="":
        folder_name = sys.argv[1]
        filename = sys.argv[2]
    else:
        folder_name=folder_name_
        filename=filename_

    # 3.2 DEXEME LEARNING ------------------------------------------------------------------------------------------------------
    print('3.2 DEXEME LEARNING: started')

    # DEFINITION OF GENERAL INPUTS
    DOF=3
    total_t=2
    show=False
    file_path_indices="../data/"+folder_name+"/indices/"

    # MATRIX2 DEFINITION
    Matrix2= get_matrix_all(folder_name,filename)[:,0:DOF]
    num_points= Matrix2.shape[0] #defined by Matrix2
    array_time=np.arange(0,total_t,(total_t/num_points))
    Matrix2=np.insert(Matrix2, 0, np.array([array_time]), axis=1)

    # From 2D to 3D
    if DOF==2:
        Matrix2=np.column_stack((Matrix2,np.zeros_like(Matrix2[:,0])))
    else:
        pass
    Matrix2_ini= np.copy(Matrix2)

    # AUXILIARY SEMICIRCLE DEFINIITION
    Matrix0=generate_canonical_x(50,total_t,num_points)

    # MATRIX2 SEGMENTATION
    Cross_Indices= get_matrix_all(filename=filename,rel_path=file_path_indices,delimiter=",")[1:]
    Matrix2_segments_list=get_segments_from_indices(Matrix2,Cross_Indices, last_point_included=True)

    # LOOP EACH MATRIX2_i SEGMENT
    Params_Matrix2_general=[]
    Params_Matrix2_segments=[]

    for i, Matrix2_i in enumerate(Matrix2_segments_list):
        Params_Matrix2_i=[]
        print(f'Trajectory {filename} - Segment {i}')
        # MATRIX2 TRANSLATION
        initial_point= np.array([0,0,0])
        Matrix2_i[:,1:4], Ttotal=translation_to_ini(initial_point, Matrix2_i[:,1:4])
        Tx, Ty, Tz= Ttotal
        Ttotal=Ttotal[0:DOF]
        Params_Matrix2_i.extend(Ttotal)
        Matrix2_i_transl= np.copy(Matrix2_i)

        # GET ROTATION ANGLES
        if DOF==2:
            PCbase=get_PCbase(Matrix2_i[:,1:4],mode=1)
        elif DOF==3:
            PCbase=get_PCbase(Matrix2_i[:,1:4],mode=1)

        Rbase=get_Rbase(PCbase) #Com que PCbase1=eye(3), no cal especificar
        Matrix2_i[:,1:4]=get_matrix2in1(Matrix2_i[:,1:4], Rbase)
        PCbase_new= np.dot(Rbase,PCbase)

        if DOF==2:
            Rbase=Rbase[0:2,0:2]
            euler_Rbasetotal_rad=np.array([np.arccos(Rbase[0,0])])
            # euler_Rbasetotal_rad=np.arccos(Rbase[0,0])
            psi=euler_Rbasetotal_rad
        elif DOF==3:
            euler_Rbasetotal_rad=Rmatrix_to_eulerangles(Rbase)
            phi, theta, psi= euler_Rbasetotal_rad

        # euler_Rbasetotal_deg= np.degrees(euler_Rbasetotal_rad)
        Params_Matrix2_i.extend(euler_Rbasetotal_rad)
        Matrix2_i_rot= np.copy(Matrix2_i)


        # GET L_x AND SCALE BY X
        final_point=np.array([100,0,0])
        total_reference_vector=final_point-initial_point
        Lx_total=Matrix2_i[-1,1] # for L_x being last value
        # Lx_total=np.max(Matrix2_i[:,1]) # for L_x being max value
        Matrix2_i[:,1:4]=scale_trajectories_x(total_reference_vector,Matrix2_i[:,1:4]) # scales always to last value

        # GET L_y and L_z
        Ly_total=np.max(Matrix2_i[:,2])
        Lz_total=np.max(Matrix2_i[:,3])
        L_total_array=np.array([Lx_total,Ly_total,Lz_total])[:DOF]
        Params_Matrix2_i.extend(L_total_array)
        Matrix2_i_scaled= np.copy(Matrix2_i)

        # GET M_xy and M_xz
        Mxy=Matrix2_i[np.argmax(Matrix2_i[:,2]),1]
        Params_Matrix2_i.append(Mxy)
        Mxz=Matrix2_i[np.argmax(Matrix2_i[:,3]),1]
        Params_Matrix2_i.append(Mxz)

        # GET AREA A
        A=get_area_2d(Matrix2_i[:,[1,2]])
        Params_Matrix2_i.append(A)
        if DOF==3:
            A2=get_area_2d(Matrix2_i[:,[1,3]])
            Params_Matrix2_i.append(A2)
        else:
            pass

        Params_Matrix2_segments.append([Params_Matrix2_i])

        # PLOT: OTHERS
        plot_ntrajectories3D([Matrix0[:,1:4],Matrix2_i_transl[:,1:4],Matrix2_i_rot[:,1:4],Matrix2_i_scaled[:,1:4]],show=show)

        # Plots to see the rotation performed:
        # plot_ntrajectories3D_vectors([Matrix0[:,1:4],Matrix2_i[:,1:4]],PCbase,Rbase)
        # plot_ntrajectories3D_vectors([Matrix0[:,1:4],scale_trajectories_x(total_reference_vector,Matrix2_i_transl[:,1:4]),Matrix2_i_scaled[:,1:4]],PCbase,Rbase)
        # plot_ntrajectories3D_vectors([Matrix0[:,1:4],scale_trajectories_x(total_reference_vector,Matrix2_i_transl[:,1:4]),Matrix2_i_scaled[:,1:4]],PCbase,Rbase=np.zeros_like(PCbase))

    print('3.2 DEXEME LEARNING: finished\n-')

    # SAVING
    Params_Matrix2_general=flatten_list(Params_Matrix2_general)
    Params_Matrix2_segments=flatten_list(Params_Matrix2_segments)

    Params_Matrix2_general = [item.tolist() if isinstance(item, np.ndarray) else item for item in Params_Matrix2_general]
    Params_Matrix2_segments = [item1.tolist() if isinstance(item1, np.ndarray) else item1 for item in Params_Matrix2_segments for item1 in item]

    Params_Total=[Params_Matrix2_general,Params_Matrix2_segments]

    print('Params_Matrix2_general',Params_Matrix2_general)
    print('Params_Matrix2_segments',Params_Matrix2_segments)
    print('Params_Matrix2_segments',Params_Total)

    file_path="../data/"+folder_name+"/params/"+filename
    save_lists_to_file(file_path,Params_Total)

    return Params_Total

if __name__ == "__main__":
    main_recognition_test()
