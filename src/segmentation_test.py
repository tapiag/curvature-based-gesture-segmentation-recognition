"""
This document contains the code relative to Section "2. UNSUPERVISED SEXEME SEGMENTATION" of the article: G. Tapia and A. Colome, "Gesture Segmentation and Recognition of Robotic Trajectories"
"""

import sys
import numpy as np
from scipy.spatial.transform import Rotation

from functions import *

# Printing options setting
np.set_printoptions(suppress=True, precision=4)
np.set_printoptions(linewidth=np.inf)

def main_segmentation_test(folder_name_="",filename_="", show=""):
    """
    This function performs unsupervised segmentation of 3D trajectories based on curvature analysis.

    Parameters:
    - folder_name_ (str): Path to the directory containing data files. If not provided, it defaults to command line arguments.
    - filename_ (str): Name of the file to be processed. If not provided, it defaults to command line arguments.
    - show (bool): If True, displays plots. Default is False.

    Returns:
    - Cross_Final_Indices_DTW (list): sequence of final segmentation indices.

    The function loads trajectory data from the specified file, preprocesses it, calculates curvature,
    segments the trajectories based on curvature analysis, and performs dissimilarity ranking to select
    final segment boundaries. It also provides options for normalization, filtration, and segmentation
    methods. Finally, it saves the indices that segment the trajectory on a text file with the same
    filename to "indices" folder.

    Notes:
    Loading:
    - Trajectory data: sequence of data points.

    Saving:
    -  Cross_Final_Indices_DTW is also saved on a text file with the same filename to "indices" folder.
    Also, the function saves the indices for the three dissimilarity metrics

    """
    # 2 UNSUPERVISED DEXEME SEGMENTATION ------------------------------------------------------------------------------------------------------
    # 2.1 DATA PREPROCESSING ------------------------------------------------------------------------------------------------------
    # 2.1.1 TRAJECTORY LOADING ------------------------------------------------------------------------------------------------------
    print('2.1.1 TRAJECTORY LOADING: started')

    # DEFINITION OF FILE PATHS
    if folder_name_=="" and filename_=="":
        folder_name = sys.argv[1]
        filename = sys.argv[2]
    else:
        folder_name=folder_name_
        filename=filename_

    # AVAILABLE DATASET INPUTS
    # time_included=[True,False]
    # DOF_list=[2,3]
    # quaternions_list=[True,False]
    # pos_derivatives_list=['pos','pos_vel','pos_vel_acc']
    # quat_derivatives_list=['pos','pos_vel','pos_vel_acc']

    # DEFINITION OF DATASET INPUTS
    time_included=False
    DOF=2
    quaternions=False
    fs=20 #|| letters: fs=100 || #WAM: fs=20

    show=False
    show_other=False

    # DEFINITION OF EXTRA DATASET INPUTS (if not filtration)
    position_derivatives='pos'
    quaternion_derivatives='pos'

    # LOADING DATA
    if "JIGSAW" in folder_name:
        JIGSAW=True
        Matrix2_ini_JIGSAW= get_matrix_all(filename=filename,rel_path=folder_name,delimiter="     ")
        Auxiliar_quat_cols=np.array([Rotation.from_matrix(rot_matrix_1d.reshape((3, 3))).as_quat() for rot_matrix_1d in Matrix2_ini_JIGSAW[:,3:12]])
        Matrix2_ini=np.column_stack((Matrix2_ini_JIGSAW[:,0:3],Matrix2_ini_JIGSAW[:,12:15],Auxiliar_quat_cols))

        time_included=False
        DOF=3
        quaternions=True
        position_derivatives='pos'
        quaternion_derivatives='pos'

    else:
        Matrix2_ini= get_matrix_all(folder_name,filename,rel_path="")

    interval_t=1/fs

    # ADDING TIME
    num_points= Matrix2_ini.shape[0]
    if not time_included:
        total_t=interval_t*num_points
        array_time=np.arange(0,(interval_t*num_points),interval_t)
        Matrix2_ini=np.insert(Matrix2_ini, 0, np.array([array_time]), axis=1)
        Matrix2_ini= np.copy(Matrix2_ini)
    else:
        total_t=Matrix2_ini[-1,0]

    # AUXILIARY SEMICIRCLE DEFINITION
    Matrix0=generate_canonical_x(1,total_t,num_points)

    print('2.1.1 TRAJECTORY LOADING: finished\n-')
    # 2.1.2 FILTRATION ------------------------------------------------------------------------------------------------------
    print('2.1.2 FILTRATION: started')

    filtration=True
    if filtration:
        position_derivatives='pos'
        quaternion_derivatives='pos'
        Pos_Matrix_ini=Matrix2_ini[:,0:(1+DOF)]

        for k_i in range(1,Pos_Matrix_ini.shape[1]):
            Pos_Matrix_ini[:,k_i] = band_stop_filter(Pos_Matrix_ini[:,k_i], fs=fs, lowcut=1.5, highcut=9, order=5)
    else:
        pass

    print('2.1.2 FILTRATION: finished\n-')

    # DIVIDING AND EXTENDING TO POS_VEL_ACC FOLLWOING MATRICES: Pos_Matrix, Quat_Matrix, Quat_Proj_Matrix
    Pos_Matrix, Quat_Matrix, Quat_Proj_Matrix=get_pos_quat_quatproj_matrices(Matrix2_ini,DOF,position_derivatives,quaternions)

    # CURVATURE CALCULATIONS. CREATING CURVATURES MATRICES (Curv_Pos_Matrix and Curv_Pos_Matrix)
    Curvature_Matrix=get_Curvature_Matrix('','', Points_Matrix_=Pos_Matrix[:,1:])
    k_pos=np.array([Curvature_Matrix[:,0]])

    if quaternions:
        Curvature_Matrix=get_Curvature_Matrix('','', Points_Matrix_=Quat_Proj_Matrix[:,1:])
        k_quat=np.array([Curvature_Matrix[:,0]])
    else:
        pass

    Curv_Pos_Matrix_ini=np.column_stack((Pos_Matrix[:,0],k_pos.T))
    Curv_Pos_Matrix=get_numerical_Vel_Acc_Matrix(Curv_Pos_Matrix_ini)

    Curv_Abs_Pos_Matrix_ini=np.column_stack((Pos_Matrix[:,0],k_pos.T))
    Curv_Abs_Pos_Matrix=np.abs(get_numerical_Vel_Acc_Matrix(Curv_Abs_Pos_Matrix_ini))

    Matrix2=np.column_stack((Curv_Pos_Matrix[:,1]))

    if quaternions:
        Curv_Quat_Matrix_ini=np.column_stack((Quat_Matrix[:,0],k_quat.T))
        Curv_Quat_Matrix=get_numerical_Vel_Acc_Matrix(Curv_Quat_Matrix_ini)

        Curv_Abs_Quat_Matrix_ini=np.column_stack((Quat_Matrix[:,0],k_quat.T))
        Curv_Abs_Quat_Matrix=np.abs(get_numerical_Vel_Acc_Matrix(Curv_Abs_Quat_Matrix_ini))

        Matrix2=np.column_stack((Pos_Matrix[:,0:4],Quat_Proj_Matrix[:,1:4],Curv_Pos_Matrix[:,1],Curv_Quat_Matrix[:,1]))
        Matrix2=np.column_stack((Pos_Matrix[:,0:10],Curv_Pos_Matrix[:,1],Curv_Quat_Matrix[:,1]))
        Matrix2=np.column_stack((Pos_Matrix[:,0:10],Curv_Pos_Matrix[:,1],Curv_Quat_Matrix[:,1]))

    else:
        pass

    # 2.1.3 DEFINITION OF PRINCIPAL SIGNALS MATRIX (SP_matrix) AND DISSIMILARITY SIGNALS MATRIX (SD_matrix) ------------------------------------------------------------------------------------------------------
    print('2.1.3 DEFINITION OF PRINCIPAL SIGNALS MATRIX & DISSIMILARITY SIGNALS MATRIX: started')
    SP_matrix=np.column_stack((Pos_Matrix[:,0],Curv_Abs_Pos_Matrix[:,2]))
    # SP_matrix=Pos_Matrix[:,0:4]
    # SP_matrix=np.column_stack((Pos_Matrix[:,0:4], Quat_Matrix[:,0:5], Pos_Matrix[:,-1],Quat_Matrix[:,-1])) # t+pos+quat+k_pos+k_quat
    # SP_matrix=np.column_stack((Pos_Matrix[:,0:4], Pos_Matrix[:,-1],Quat_Matrix[:,-1])) # t+pos+k_pos+k_quat
    # SP_matrix=np.column_stack((Pos_Matrix[:,0],Pos_Matrix[:,-1],Quat_Matrix[:,-1])) # t+k_pos+k_quat
    # SP_matrix=np.column_stack((Pos_Matrix[:,0],Pos_Matrix[:,-1], Curv_Pos_Matrix[:,-2],Curv_Abs_Pos_Matrix[:,-2])) # t+k_pos+k_quat+vel_k_pos+vel_k_quat
    # SP_matrix=np.column_stack((Pos_Matrix[:,0],Curv_Abs_Pos_Matrix[:,-2],Curv_Abs_Quat_Matrix[:,-2]))
    # SP_matrix=np.column_stack((Pos_Matrix[:,0],Curv_Abs_Pos_Matrix[:,-2]))
    # SP_matrix=np.column_stack((Pos_Matrix[:,0],Curv_Abs_Quat_Matrix[:,-2],Curv_Abs_Quat_Matrix[:,-2])) # t+k_pos+k_quat+vel_k_pos+vel_k_quat

    SD_matrix=Pos_Matrix[:,0:4]

    # NORMALIZATION
    normalization=False
    if normalization:
        # SP_matrix=np.clip(SP_matrix, None, 300) # consider to clip matrix if there are extreme values
        for k_i in range(1,SP_matrix.shape[1]):
            # SP_matrix[:,k_i]=normalize_by_meanandvariance(SP_matrix[:,k_i])
            SP_matrix[:,k_i]=(normalize_by_max(SP_matrix[:,k_i]).T)
        SP_matrix_norm=np.copy(SP_matrix)
    else:
        pass

    # COLUMNS SUM
    sum_columns_segmentation=False
    if sum_columns_segmentation:
        SP_matrix[:,1:] = np.array([np.sum(SP_matrix[:,1:], axis=1)]).T
        SP_matrix= SP_matrix[:,[0,1]]
    else:
        pass

    print('2.1.3 DEFINITION OF PRINCIPAL SIGNALS MATRIX & DISSIMILARITY SIGNALS MATRIX: finished\n-')
    # 2.2 INITIAL CANDIDATES SELECTION ------------------------------------------------------------------------------------------------------
    print('2.2 INITIAL CANDIDATES SELECTION: started')

    # CLIPPING
    # (Clipping is defined now and applied inside segementation method)
    # clip_value=250 # for letters
    clip_value=300 # best for all
    print('clip_value:',clip_value)
    min_of_min_filtration=15


    # SEGMENTATION
    segmentation_method='Max_Values_Method'
    if segmentation_method=='Max_Values_Method': # method described by A. Colome and C. Torras, "A topological extension of movement primitives for curvature modulation and sampling of robot motion".
        Cross_Ini_Indices_Total=[]
        Cross_Ini_Indices=[]

        for k_i in range(1,SP_matrix.shape[1]):
            CrossArray_k_i=Parameter_FiltrationandSelection(SP_matrix[:,k_i],last_point_included=True,clip_value=clip_value, min_of_min_filtration=min_of_min_filtration) # to obtain max_values
            Cross_Ini_Indices_k_i=CrossArray_k_i
            Cross_Ini_Indices_Total.extend(Cross_Ini_Indices_k_i)
            Cross_Ini_Indices.extend(Cross_Ini_Indices_k_i)
            # print(f'Candidates proposed by {k_i}: {str(Cross_Ini_Indices_k_i)}')

        Cross_Ini_Indices=np.sort(np.unique(Cross_Ini_Indices))

    elif segmentation_method=='Persistence_Method':  # alternative method
        Cross_Ini_Indices_Total=[]
        Cross_Ini_Indices=[]

        for k_i in range(1,SP_matrix.shape[1]):
            SP_matrix_clipped=np.clip(SP_matrix[:,[0,k_i]], None, clip_value)
            CrossArray_k_i=trajectory_best_peaks(SP_matrix_clipped,show=True)[2] # to obtain max_values, threshold value should be adjusted
            # CrossArray_k_i=trajectory_best_peaks(SP_matrix[:,[0,k_i]],show=True)[0] # to obtain max_and_min_values, threshold value should be adjusted
            Cross_Ini_Indices_k_i=CrossArray_k_i
            Cross_Ini_Indices_Total.extend(Cross_Ini_Indices_k_i)
            Cross_Ini_Indices.extend(Cross_Ini_Indices_k_i)
            # print(f'Candidates proposed by {k_i}: {str(Cross_Ini_Indices_k_i)}')

        Cross_Ini_Indices=np.sort(np.unique(Cross_Ini_Indices))

    # plot_trajectories_split(Trajectories_split_list)

    print('Cross_Ini_Indices',Cross_Ini_Indices) # last point may be included

    print('2.2 INITIAL CANDIDATES SELECTION: finished\n-')

    # 2.3 DISSIMILARITY RANKING ------------------------------------------------------------------------------------------------------
    # (high computational cost)

    print('2.3 DISSIMILARITY RANKING: started')

    Cross_Final_Indices_H=[]
    Cross_Final_Indices_DF=[]
    Cross_Final_Indices_DTW=[]
    if len(Cross_Ini_Indices[:-1])!=0:
        # DISTANCES MATRIX FOR ALL CANDIDATES
        # dissim_comparison_method_options=['until_next_segment','indices_before_and_after','dist_before_and_after','all']
        dissim_comparison_method='dist_before_and_after'
        perc_comparison=(1/5)/2 #min_segment/2
        perc_distance=((1/5)/2)/50

        H_segments_matrix, DF_segments_matrix, DTW_segments_matrix= get_distance_Matrix(Pos_Matrix[:,0:4], Cross_Ini_Indices[:-1], dissim_comparison_method, perc_distance=perc_distance)

        H_segments_matrix[:,0]=Cross_Ini_Indices[:-1].T
        DF_segments_matrix[:,0]=Cross_Ini_Indices[:-1].T
        DTW_segments_matrix[:,0]=Cross_Ini_Indices[:-1].T

        print('H_segments_matrix \n',H_segments_matrix)
        print('DF_segments_matrix \n',DF_segments_matrix)
        print('DTW_segments_matrix \n',DTW_segments_matrix)

        # 2.4 MAXIMUM SCORE SELECTION: MINIMUM SEGMENT FILTER
        # INPUTS
        dissim_select_method_options=['min_segment','nms_3','threshold_selection']
        dissim_select_method=['min_segment']
        min_segment_criteria='min_dist_criteria' #only if 'min_segment' in dissim_select_method
        print('\nmin_segment_criteria: ', min_segment_criteria)
        sum_columns_dissim=False

        # COLUMNS SUM CONDITION FOR COMBINED ANALYSIS
        if sum_columns_dissim==True:
            H_segments_matrix[:,1:] = np.array([np.sum(H_segments_matrix[:,1:], axis=1)]).T
            H_segments_matrix= H_segments_matrix[:,[0,1]]
            DF_segments_matrix[:,1:] = np.array([np.sum(DF_segments_matrix[:,1:], axis=1)]).T
            DF_segments_matrix= DF_segments_matrix[:,[0,1]]
            DTW_segments_matrix[:,1:] = np.array([np.sum(DTW_segments_matrix[:,1:], axis=1)]).T
            DTW_segments_matrix= DTW_segments_matrix[:,[0,1]]

        else:
            pass

        # MAXIMUM SCORE SELECTION
        for s_col in range(1,H_segments_matrix.shape[1]):
            H_segments_matrix_s_col=H_segments_matrix[:,[0,s_col]]
            DF_segments_matrix_s_col=DF_segments_matrix[:,[0,s_col]]
            DTW_segments_matrix_s_col=DTW_segments_matrix[:,[0,s_col]]

            if 'min_segment' in dissim_select_method:
                if min_segment_criteria=='min_time_criteria':
                    min_segment=len(SP_matrix)/7 #variable=20

                    print('H_segments_matrix_s_col')
                    Maxima_Indices_s_col_H=apply_min_segment(H_segments_matrix_s_col,min_segment=min_segment,last_total_index=len(SP_matrix)-1)
                    print('\nMaxima_Indices_s_col_DF')
                    Maxima_Indices_s_col_DF=apply_min_segment(DF_segments_matrix_s_col,min_segment=min_segment,last_total_index=len(SP_matrix)-1)
                    print('\nMaxima_Indices_s_col_DTW')
                    Maxima_Indices_s_col_DTW=apply_min_segment(DTW_segments_matrix_s_col,min_segment=min_segment,last_total_index=len(SP_matrix)-1)
                    print('\n')

                    H_segments_matrix_s_col=H_segments_matrix_s_col[Maxima_Indices_s_col_H,:]
                    DF_segments_matrix_s_col=DF_segments_matrix_s_col[Maxima_Indices_s_col_DF,:]
                    DTW_segments_matrix_s_col=DTW_segments_matrix_s_col[Maxima_Indices_s_col_DTW,:]

                elif min_segment_criteria=='min_dist_criteria':
                    min_segment=len(SP_matrix)/7
                    cumulative_distance_all,cumulative_array=get_cumulative_distance(Pos_Matrix[:,1:4])
                    # min_dist=cumulative_distance_all/20
                    min_dist=np.mean(np.gradient(cumulative_array))*min_segment

                    print('H_segments_matrix_s_col')
                    Maxima_Indices_s_col_H=apply_min_segment(H_segments_matrix_s_col,min_dist=min_dist,last_total_index=len(SP_matrix)-1,cumulative_array=cumulative_array)
                    print('\nMaxima_Indices_s_col_DF')
                    Maxima_Indices_s_col_DF=apply_min_segment(DF_segments_matrix_s_col,min_dist=min_dist,last_total_index=len(SP_matrix)-1,cumulative_array=cumulative_array)
                    print('\nMaxima_Indices_s_col_DTW')
                    Maxima_Indices_s_col_DTW=apply_min_segment(DTW_segments_matrix_s_col,min_dist=min_dist,last_total_index=len(SP_matrix)-1,cumulative_array=cumulative_array)
                    print('\n')

                    H_segments_matrix_s_col=H_segments_matrix_s_col[Maxima_Indices_s_col_H,:]
                    DF_segments_matrix_s_col=DF_segments_matrix_s_col[Maxima_Indices_s_col_DF,:]
                    DTW_segments_matrix_s_col=DTW_segments_matrix_s_col[Maxima_Indices_s_col_DTW,:]
                else:
                    raise ValueError("MIN_SEGMENT METHOD NOT INTRODUCED")

            if 'nms_3' in dissim_select_method:
                print(H_segments_matrix_s_col[:,1])
                Maxima_Indices_s_col_H=nms_3_neighborhood_supression(H_segments_matrix_s_col[:,1])

                Maxima_Indices_s_col_DF=nms_3_neighborhood_supression(DF_segments_matrix_s_col[:,1])  # neighborhood_size=3

                Maxima_Indices_s_col_DTW=nms_3_neighborhood_supression(DTW_segments_matrix_s_col[:,1])  # neighborhood_size=3

                H_segments_matrix_s_col=H_segments_matrix_s_col[Maxima_Indices_s_col_H,:]
                DF_segments_matrix_s_col=DF_segments_matrix_s_col[Maxima_Indices_s_col_DF,:]
                DTW_segments_matrix_s_col=DTW_segments_matrix_s_col[Maxima_Indices_s_col_DTW,:]


            if 'threshold_selection' in dissim_select_method:
                # list_filt_values_list=(np.clip(H_segments_matrix_s_col[:,1][1:len(H_segments_matrix_s_col[:,1])-1], None, 50))
                # exp_aux_filt=np.exp(list_filt_values_list)
                # min_filtration=np.log(np.mean(exp_aux_filt)+2.0*np.std(exp_aux_filt))
                # threshold_selection=np.mean(H_segments_matrix_s_col[:,1])+np.std(H_segments_matrix_s_col[:,1])
                threshold_selection=np.mean(H_segments_matrix_s_col[:,1])
                Maxima_Indices_s_col_H= np.where(H_segments_matrix_s_col[:,1]> threshold_selection)[0]

                threshold_selection=np.mean(DF_segments_matrix_s_col[:,1])
                Maxima_Indices_s_col_DF= np.where(DF_segments_matrix_s_col[:,1]> threshold_selection)[0]

                threshold_selection=np.mean(DTW_segments_matrix_s_col[:,1])
                Maxima_Indices_s_col_DTW= np.where(DTW_segments_matrix_s_col[:,1]> threshold_selection)[0]

                H_segments_matrix_s_col=H_segments_matrix_s_col[Maxima_Indices_s_col_H,:]
                DF_segments_matrix_s_col=DF_segments_matrix_s_col[Maxima_Indices_s_col_DF,:]
                DTW_segments_matrix_s_col=DTW_segments_matrix_s_col[Maxima_Indices_s_col_DTW,:]

            Cross_Final_Indices_H.extend(H_segments_matrix_s_col[:,0])
            Cross_Final_Indices_DF.extend(DF_segments_matrix_s_col[:,0])
            Cross_Final_Indices_DTW.extend(DTW_segments_matrix_s_col[:,0])

        Cross_Final_Indices_H=np.sort(np.unique(Cross_Final_Indices_H))
        Cross_Final_Indices_DF=np.sort(np.unique(Cross_Final_Indices_DF))
        Cross_Final_Indices_DTW=np.sort(np.unique(Cross_Final_Indices_DTW))

    else:
        pass

    print('Cross_Final_Indices_H: ',Cross_Final_Indices_H)
    print('Cross_Final_Indices_DF: ',Cross_Final_Indices_DF)
    print('Cross_Final_Indices_DTW: ',Cross_Final_Indices_DTW)

    print('2.3 DISSIMILARITY RANKING: finished\n-')

    # PLOT: TRAJECTORIES SPLIT
    Trajectory_segments_list=get_segments_from_indices(Pos_Matrix[:,1:4],Cross_Ini_Indices,last_point_included=True)
    plot_trajectories_split(Trajectory_segments_list,title='Initial Indices Segmented 3D trajectory',show=show_other,plot_indices=True)

    Trajectory_segments_list=get_segments_from_indices(Pos_Matrix[:,1:4],Cross_Final_Indices_H,last_point_included=False)
    plot_trajectories_split(Trajectory_segments_list,title='Hausdorff Segmented 3D trajectory',show=show_other,plot_indices=True)

    Trajectory_segments_list=get_segments_from_indices(Pos_Matrix[:,1:4],Cross_Final_Indices_DF,last_point_included=False)
    plot_trajectories_split(Trajectory_segments_list,title='Discrete-Frechet Segmented 3D trajectory',show=show_other,plot_indices=True)

    Trajectory_segments_list=get_segments_from_indices(Pos_Matrix[:,1:4],Cross_Final_Indices_DTW,last_point_included=False)
    plot_trajectories_split(Trajectory_segments_list,title='Dynamic Time Warping Segmented 3D trajectory',show=show,plot_indices=True)

    # PLOT: OTHERS
    # plot_ntrajectories3D([Matrix2_ini[:,1:4],Pos_Matrix[:,1:4]])
    plot_trajectory_byaxis(Pos_Matrix[:,1:4],time=total_t)

    plt.show()

    # SAVING
    saving=True
    saving_JIGSAW=False

    if saving:
        file_path="../data/"+folder_name+"/indices/"+str(filename[:-4]+"_H"+".txt")
        Cross_Final_Indices_H=np.append(np.append(0, Cross_Final_Indices_H),len(SP_matrix))
        save_cross_indices(Cross_Final_Indices_H, file_path)
        file_path="../data/"+folder_name+"/indices/"+str(filename[:-4]+"_DF"+".txt")
        Cross_Final_Indices_DF=np.append(np.append(0, Cross_Final_Indices_DF),len(SP_matrix))
        save_cross_indices(Cross_Final_Indices_DF, file_path)
        file_path="../data/"+folder_name+"/indices/"+str(filename[:-4]+"_DTW"+".txt")
        Cross_Final_Indices_DTW=np.append(np.append(0, Cross_Final_Indices_DTW),len(SP_matrix))
        save_cross_indices(Cross_Final_Indices_DTW, file_path)

        # Final indices are saved using the selected method (DTW)
        file_path="../data/"+folder_name+"/indices/"+str(filename[:-4]+".txt")
        save_cross_indices(Cross_Final_Indices_DTW, file_path)

    elif saving_JIGSAW:
        file_path="../data/"+folder_name[:-12]+"/auto_transcriptions/"+str(filename[:-4]+"_H"+".txt")
        Cross_Final_Indices_H=np.append(np.append(0, Cross_Final_Indices_H),len(SP_matrix))
        save_cross_indices_transcriptions(Cross_Final_Indices_H, file_path)
        file_path="../data/"+folder_name[:-12]+"/auto_transcriptions/"+str(filename[:-4]+"_DF"+".txt")
        Cross_Final_Indices_DF=np.append(np.append(0, Cross_Final_Indices_DF),len(SP_matrix))
        save_cross_indices_transcriptions(Cross_Final_Indices_DF, file_path)
        file_path="../data/"+folder_name[:-12]+"/auto_transcriptions/"+str(filename[:-4]+"_DTW"+".txt")
        Cross_Final_Indices_DTW=np.append(np.append(0, Cross_Final_Indices_DTW),len(SP_matrix))
        save_cross_indices_transcriptions(Cross_Final_Indices_DTW, file_path)

    return Cross_Final_Indices_DTW

if __name__ == "__main__":
    main_segmentation_test()
