"""
This document contains all the funtions used on the article: G. Tapia and A. Colome, "Gesture Segmentation and Recognition of Robotic Trajectories"

Considerations:
    - The repited function are only defined on its first appear

"""

import numpy as np
from scipy.spatial.transform import Rotation
import numpy as np
from matplotlib import pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.signal import butter, filtfilt
from sklearn.mixture import GaussianMixture
import pandas as pd
import matplotlib
import math

np.set_printoptions(suppress=True, precision=4)
np.set_printoptions(linewidth=np.inf)

"""
This section contains all the funtions used on the file: trajectories_segmentation_letters_test.py" <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
"""

def get_matrix_all(folder_name="", filename="", abs_path="", rel_path="", delimiter=",", strings=False):
    """
    Load a matrix from a specified file path.

    Args:
        folder_name (str): Date path for file location. Defaults to "".
        filename (str): Name of the file to load. Defaults to "".
        abs_path (str): Absolute file path. Defaults to "".
        rel_path (str): Relative file path. Defaults to "".
        delimiter (str): Delimiter for the file. Defaults to ",".
        strings (bool): Whether the data contains strings. Defaults to False.

    Returns:
        numpy.ndarray: Loaded matrix data.
    """

    # Construct the full file path based on provided arguments
    if abs_path != "":
        path = abs_path + "/" + filename
    elif rel_path != "":
        path = rel_path + "/" + filename
    elif abs_path == "none_path":
        path = filename
    else:
        # Splines loading by default
        path = "../data/" + folder_name + "/splines/" + filename

    # Load the matrix data from the file
    if "JIGSAW" in path:
        Matrix = np.genfromtxt(path, delimiter=delimiter)
    elif strings:
        Matrix = np.loadtxt(path, dtype=str)
        # np.genfromtxt(path, delimiter=delimiter)
    else:
        Matrix = np.loadtxt(path, delimiter=delimiter)
    # Matrix= Matrix[:,:]

    return Matrix

def generate_canonical_x(radius, total_time, num_points):
    """
    Generate a canonical trajectory along the x-axis.

    Args:
        radius (float): Radius of the semicircle.
        total_time (float): Total time duration of the trajectory.
        num_points (int): Number of points to generate.

    Returns:
        numpy.ndarray: Matrix representing the canonical trajectory.
    """

    # Parameters of the semicircle
    center = np.array([radius, 0, 0])

    # Generate x, y, and z coordinates
    x = np.linspace(center[0] - radius, center[0] + radius, num_points)
    y = center[1] + np.sqrt(radius ** 2 - (x - center[0]) ** 2)
    z = center[2] + np.zeros_like(x)

    # Create a matrix representing the canonical trajectory
    Matrix_canonical = np.transpose([np.zeros(num_points), x, y, z])

    # # TO SAVE IT ON .txt
    # Matrix1 = generate_canonical(1, 5, 100)
    # Points_Matrix = get_numerical_Vel_Acc_Matrix(Matrix1, 5, 100)
    # save_trajectory(Points_Matrix, "../data/canonical/splines/semicircle_R0p5_spline.txt")

    return Matrix_canonical



def plot_ntrajectories3D(trajectories, show=True, scale=50, name='Figure'):
    """
    Plot multiple 3D trajectories.

    Args:
        trajectories (list): List of trajectory matrices to plot.
        show (bool): Whether to display the plot. Defaults to True.
        scale (float): Scaling factor for the plot. Defaults to 1.
        name (str): Name of the plot. Defaults to 'Figure'.
    """

    # Create a new figure and axis
    fig = plt.figure(name)
    ax = fig.add_subplot(111, projection='3d')
    i=0

    # Plot each trajectory in the list
    for traj in trajectories:
        ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], label='Trajectory '+str(i))
        i=i+1

    # Additional configurations
    ax.set_xlabel('X')
    # ax.set_xticks(range(-2*scale,2*scale))
    ax.set_xlim([-2*scale,2*scale])
    ax.set_ylabel('Y')
    # ax.set_yticks(range(-2*scale,2*scale))
    ax.set_ylim([-2*scale,2*scale])
    ax.set_zlabel('Z')
    # ax.set_zticks(range(-2*scale,2*scale))
    ax.set_zlim([-2*scale,2*scale])
    ax.legend()
    ax.set_box_aspect([1,1,1])

    # Show the plot if 'show' is True
    if show:
        plt.show()
    else:
        pass

def plot_vectors(vectors, fig, ax):
    """
    Plot 3D vectors on the given figure and axes.

    Args:
        vectors (numpy.ndarray): Array of vectors to plot.
        fig (matplotlib.figure.Figure): The figure object.
        ax (matplotlib.axes._subplots.Axes3DSubplot): The 3D axes object.

    """
    # Normalize vectors if needed (currently no scaling is applied)
    vectors = vectors / 1
    # Define colors for the vectors
    colors = ['r', 'g', 'b']
    # Define the origin points for the vectors
    points = np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0]])

    # Plot each vector
    for i in range(3):
        x, y, z = points[i]
        u, v, w = vectors[i]
        # Plot the vector as a quiver
        ax.quiver(x, y, z, u, v, w, color=colors[i], label=f'Vector {i+1}')

    # Additional plot settings (commented out)
    # ax.set_xlim([0, 1.5])
    # ax.set_ylim([0, 1.5])
    # ax.set_zlim([0, 1.5])
    # ax.set_xlabel('X')
    # ax.set_ylabel('Y')
    # ax.set_zlabel('Z')
    # ax.legend()

def plot_ntrajectories3D_vectors(trajectories,PCbase,Rbase,scale=50):
    """
    Plot multiple 3D trajectories with vectors.

    Args:
        trajectories (list): List of trajectory matrices to plot.
        PCbase (numpy.ndarray): Principal components matrix.
        Rbase (numpy.ndarray): Rotation matrix.
        scale (float): Scaling factor for the plot. Defaults to 1.
    """

    # Create a new figure and axis
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    i=0

    # Plot each trajectory in the list
    for traj in trajectories:
        ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], label='Trajectory '+str(i))
        if i==0:
            pass
        if i==1:
            vectors = np.transpose(PCbase)
            plot_vectors(vectors*scale,fig,ax)
            vectors2 = np.transpose((np.dot(Rbase,PCbase)))
            plot_vectors(vectors2*scale,fig,ax)
            pass
        else:
            pass
        i=i+1

    # Additional configurations
    ax.set_xlabel('X')
    # ax.set_xticks(range(-2*scale,2*scale))
    ax.set_xlim([-2*scale,2*scale])
    ax.set_ylabel('Y')
    # ax.set_yticks(range(-2*scale,2*scale))
    ax.set_ylim([-2*scale,2*scale])
    ax.set_zlabel('Z')
    # ax.set_zticks(range(-2*scale,2*scale))
    ax.set_zlim([-2*scale,2*scale])
    ax.legend()
    ax.set_box_aspect([1,1,1])

    # Show the plot
    plt.show()

def band_stop_filter(signal, fs=100, lowcut=0.5, highcut=2.5, order=5):
    """
    Apply a band-stop filter to a signal.

    Args:
        signal (numpy.ndarray): Input signal.
        fs (float): Sampling frequency of the signal. Defaults to 100.
        lowcut (float): Low cutoff frequency. Defaults to 0.5.
        highcut (float): High cutoff frequency. Defaults to 2.5.
        order (int): Filter order. Defaults to 5.

    Returns:
        numpy.ndarray: Filtered signal.
    """

    # Calculate filter parameters
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist

    # Apply band-stop filter
    b, a = butter(order, [low, high], btype='bandstop')
    filtered_signal = filtfilt(b, a, signal)

    return filtered_signal

def get_pos_quat_quatproj_matrices(Matrix2_ini, DOF, position_derivatives, quaternions):
    """
    Convert position and quaternion matrices to a matrix 3D matrix with position, velocity and acceleration columns

    Args:
        Matrix2_ini (numpy.ndarray): Initial matrix containing trajectory data.
        DOF (int): Degrees of freedom (2D or 3D).
        position_derivatives (str): Type of position derivatives ('pos', 'pos_vel', 'pos_vel_acc').
        quaternions (bool): Flag indicating whether quaternion data is present.

    Returns:
        tuple: Processed position matrix, quaternion matrix, and quaternion projection matrix.
    """

    Pos_Matrix = None
    Quat_Matrix = None
    Quat_Proj_Matrix = None

    # Process position derivatives
    if position_derivatives == 'pos':
        Pos_Matrix_ini = Matrix2_ini[:, 0:(1 + DOF)]
        Pos_Matrix = get_numerical_Vel_Acc_Matrix(Pos_Matrix_ini)
        quat_ini_index = 1 + DOF
    elif position_derivatives == 'pos_vel':
        Pos_Matrix_ini = Matrix2_ini[:, 0:(1 + DOF * 2)]
        Pos_Matrix = get_numerical_Vel_Acc_Matrix(Pos_Matrix_ini[:, 0:1 + DOF])
        quat_ini_index = 1 + 2 * DOF
    elif position_derivatives == 'pos_vel_acc':
        Pos_Matrix = Matrix2_ini[:, 0:(1 + DOF * 3)]
        quat_ini_index = 1 + 3 * DOF

    # Process quaternion data if present
    if quaternions:
        if quaternion_derivatives == 'pos':
            Quat_Matrix_ini = Matrix2_ini[:, quat_ini_index:(quat_ini_index + (1 + DOF))]
            Quat_Matrix_ini = np.column_stack((Matrix2_ini[:, 0], Quat_Matrix_ini))
            Quat_Matrix = get_numerical_Vel_Acc_Matrix(Quat_Matrix_ini)
        elif quaternion_derivatives == 'pos_vel':
            Quat_Matrix_ini = Matrix2_ini[:, quat_ini_index:(quat_ini_index + 2 * (1 + DOF))]
            Quat_Matrix_ini = np.column_stack((Matrix2_ini[:, 0], Quat_Matrix_ini))
            Quat_Matrix = get_numerical_Vel_Acc_Matrix(Quat_Matrix_ini[:, 0:1 + 1 + DOF])
        elif quaternion_derivatives == 'pos_vel_acc':
            Quat_Matrix_ini = Matrix2_ini[:, quat_ini_index:(quat_ini_index + 3 * (1 + DOF))]
            Quat_Matrix_ini = np.column_stack((Matrix2_ini[:, 0], Quat_Matrix_ini))
    else:
        pass

    # Process quaternion projection if quaternions are present
    quaternions_projection = quaternions
    if quaternions_projection:
        # Project quaternions to TS to convert them to 3D
        Quat_Proj_ini = np.array([quaternion_to_ts_exp(q / (np.linalg.norm(q))) for q in Quat_Matrix[:, 1:5]])
        Quat_Proj_Matrix_ini = np.column_stack((Quat_Matrix[:, 0], Quat_Proj_ini))
        Quat_Proj_Matrix = get_numerical_Vel_Acc_Matrix(Quat_Proj_Matrix_ini)

    # Adjust matrices from 2D to 3D if DOF is 2
    if DOF == 2:
        if not quaternions:
            Pos_Matrix = np.insert(Pos_Matrix, 3, np.zeros_like(Pos_Matrix[:, 0]).T, axis=1)
            Pos_Matrix = np.insert(Pos_Matrix, 6, np.zeros_like(Pos_Matrix[:, 0]).T, axis=1)
            Pos_Matrix = np.insert(Pos_Matrix, 9, np.zeros_like(Pos_Matrix[:, 0]).T, axis=1)
        else:
            Quat_Matrix = np.insert(Quat_Matrix, 4, np.zeros_like(Quat_Matrix[:, 0]).T, axis=1)
            Quat_Matrix = np.insert(Quat_Matrix, 8, np.zeros_like(Quat_Matrix[:, 0]).T, axis=1)
            Quat_Matrix = np.insert(Quat_Matrix, 12, np.zeros_like(Quat_Matrix[:, 0]).T, axis=1)

            Quat_Proj_Matrix = np.insert(Quat_Proj_Matrix, 3, np.zeros_like(Quat_Matrix[:, 0]).T, axis=1)
            Quat_Proj_Matrix = np.insert(Quat_Proj_Matrix, 6, np.zeros_like(Quat_Matrix[:, 0]).T, axis=1)
            Quat_Proj_Matrix = np.insert(Quat_Proj_Matrix, 9, np.zeros_like(Quat_Matrix[:, 0]).T, axis=1)
    else:
        pass

    return Pos_Matrix, Quat_Matrix, Quat_Proj_Matrix

def get_numerical_Vel_Acc_Matrix(positions): #pos-vel-accç
    """
    Calculate velocity and acceleration matrices from position data.

    Args:
        positions (numpy.ndarray): Matrix representing position data.

    Returns:
        numpy.ndarray: Matrix representing position, velocity, and acceleration data.
    """

    if positions.shape[1]==4:
        t, x, y, z = zip(*positions)

        # Calculate velocity in each dimension
        dx_dt = np.gradient(x, t)
        dy_dt = np.gradient(y, t)
        dz_dt = np.gradient(z, t)

        # Combine the components to get the overall velocity at each point
        velocity = np.column_stack((dx_dt, dy_dt, dz_dt))

        # Calculate acceleration in each dimension
        dx_dt2 = np.gradient(dx_dt, t)
        dy_dt2 = np.gradient(dy_dt, t)
        dz_dt2 = np.gradient(dz_dt, t)

        # Combine the components to get the overall acceleration at each point
        acceleration = np.column_stack((dx_dt2, dy_dt2, dz_dt2))

    elif positions.shape[1]==3: #2D
        t, x, y = zip(*positions)

        # Calculate velocity in each dimension
        dx_dt = np.gradient(x, t)
        dy_dt = np.gradient(y, t)

        # Combine the components to get the overall velocity at each point
        velocity = np.column_stack((dx_dt, dy_dt))

        # Calculate acceleration in each dimension
        dx_dt2 = np.gradient(dx_dt, t)
        dy_dt2 = np.gradient(dy_dt, t)

        # Combine the components to get the overall acceleration at each point
        acceleration = np.column_stack((dx_dt2, dy_dt2))

    elif positions.shape[1]==2: #1D
        t, x = zip(*positions)

        # Calculate velocity in each dimension
        dx_dt = np.gradient(x, t)

        # Combine the components to get the overall velocity at each point
        velocity = dx_dt

        # Calculate acceleration in each dimension
        dx_dt2 = np.gradient(dx_dt, t)

        # Combine the components to get the overall acceleration at each point
        acceleration = dx_dt2

    elif positions.shape[1]==5:
        t, v, x, y, z = zip(*positions)

        # Calculate velocity in each dimension
        dv_dt = np.gradient(v, t)
        dx_dt = np.gradient(x, t)
        dy_dt = np.gradient(y, t)
        dz_dt = np.gradient(z, t)

        # Combine the components to get the overall velocity at each point
        velocity = np.column_stack((dv_dt, dx_dt, dy_dt, dz_dt))

        # Calculate acceleration in each dimension
        dv_dt2 = np.gradient(dv_dt, t)
        dx_dt2 = np.gradient(dx_dt, t)
        dy_dt2 = np.gradient(dy_dt, t)
        dz_dt2 = np.gradient(dz_dt, t)

        # Combine the components to get the overall acceleration at each point
        acceleration = np.column_stack((dv_dt2, dx_dt2, dy_dt2, dz_dt2))
    else:
        print('ERROR on positions.shape[1] = ',positions.shape[1])

    # Combine position, velocity, and acceleration matrices
    Points_Matrix= np.column_stack((positions, velocity, acceleration))

    return Points_Matrix

def quaternion_to_ts_exp(unit_quaternion):
    """
    Convert quaternion to exponential map.

    Args:
        unit_quaternion (numpy.ndarray): Unit quaternion.

    Returns:
        numpy.ndarray: Exponential map representation.
    """
    a = unit_quaternion
    v = a[0]
    u = a[1:]

    # Compute the logarithmic map
    norm_u = np.linalg.norm(u)
    if norm_u != 0:
        log_a = np.arccos(v) * (u / norm_u)
    else:
        log_a = np.array([0, 0, 0]).T

    return log_a

def get_Curvature_Matrix(folder_name_, filename_, Points_Matrix_=''):
    """
    Calculate curvature matrix from position data.

    Args:
        folder_name_ (str): Date path.
        filename_ (str): Filename.
        Points_Matrix_ (numpy.ndarray): Matrix representing position data. Defaults to ''.

    Returns:
        numpy.ndarray: Curvature matrix.
    """

    DOF = 3

    if str(Points_Matrix_) != '':
        Points_Matrix = Points_Matrix_

    else:
        folder_name = folder_name_
        filename = filename_

        # Load data from file
        path = "../data/" + folder_name + "/splines/" + filename
        Points_Matrix = np.loadtxt(path, delimiter=",")

    num_rows, num_cols = np.shape(Points_Matrix)

    Curvature_Matrix = np.zeros((1, 5))
    Curvature_Matrix_all = np.zeros((1, 17))

    # For starting point
    pos_local = Points_Matrix[0, 0:DOF]
    vel_local = Points_Matrix[0, DOF:2 * DOF]
    acc_local = Points_Matrix[0, 2 * DOF:3 * DOF]

    pos_plus1 = Points_Matrix[1, 0:DOF]
    vel_plus1 = Points_Matrix[1, DOF:2 * DOF]
    acc_plus1 = Points_Matrix[1, 2 * DOF:3 * DOF]

    for irow in range(1, (num_rows - 1)):  # Avoiding starting and ending point
        # Extracting position, velocity and acceleration (of t, t-1, t+1)
        pos_minus1 = pos_local
        vel_minus1 = vel_local
        acc_minus1 = acc_local

        pos_local = pos_plus1
        vel_local = vel_plus1
        acc_local = acc_plus1

        pos_plus1 = Points_Matrix[irow + 1, 0:DOF]
        vel_plus1 = Points_Matrix[irow + 1, DOF:2 * DOF]
        acc_plus1 = Points_Matrix[irow + 1, 2 * DOF:3 * DOF]

        # Curvature
        if np.linalg.norm(vel_local) == 0:
            k = 0
        else:
            k = (np.linalg.norm(np.cross(vel_local, acc_local))) / ((np.linalg.norm(vel_local)) ** 3)

        # Radius of Curvature
        if np.linalg.norm(k) == 0:
            radiusk = 10 ** 3
        else:
            radiusk = 1 / k

        # n
        a = pos_local - pos_minus1
        b = pos_plus1 - pos_local
        c = np.cross(b, a)

        if np.linalg.norm(c) == 0:  # ?
            n = np.array([0, 0, 0])
        else:
            n = (np.cross(vel_local, c)) / (np.linalg.norm(np.cross(vel_local, c)))

        # Center of Curvature
        centerk = pos_local + radiusk * n

        # Storage of important variables
        vectork = [k, radiusk, centerk[0], centerk[1], centerk[2]]
        Curvature_Matrix = np.append(Curvature_Matrix, np.array([vectork[0:5]]), axis=0)

    # Curvature_Matrix[0,:]=np.append(Curvature_Matrix,np.array([vectork[0:5]]),axis=0)
    Curvature_Matrix[0, :] = Curvature_Matrix[1, :]
    Curvature_Matrix = np.append(Curvature_Matrix, np.array([vectork[0:5]]), axis=0)
    # Storage of all variables
    # vectork_all=[k,radiusk,centerk[0],centerk[1],centerk[2],n[0],n[1],n[2],a[0],a[1],a[2],b[0],b[1],b[2],c[0],c[1],c[2]]
    # Curvature_Matrix_all=np.append(Curvature_Matrix_all,np.array([vectork_all]),axis=0)

    return Curvature_Matrix

def normalize_by_max(input_array):
    """
    Normalize an array by its maximum value.

    Args:
        input_array (numpy.ndarray): Input array.

    Returns:
        numpy.ndarray: Normalized array.
    """
    max_value = np.max(np.abs(input_array))
    normalized_array = input_array / max_value
    return normalized_array

def normalize_by_meanandvariance(raw_signal, min_in_zero=False):
    """
    Normalize an array by mean and variance.

    Args:
        raw_signal (numpy.ndarray): Input signal.
        min_in_zero (bool): Whether to make the minimum value zero. Defaults to False.

    Returns:
        numpy.ndarray: Normalized signal.
    """

    # Calculate mean and variance
    mean_value = np.mean(raw_signal)
    variance_value = np.var(raw_signal)

    # Apply normalization formula
    normalized_signal = (raw_signal - mean_value) / variance_value

    if min_in_zero:
        normalized_signal = normalized_signal + np.abs(np.min(normalized_signal))
    else:
        pass

    return normalized_signal

# 2.2 INITIAL CANDIDATES SELECTION ------------------------------------------------------------------------------------------------------

def CurveFiltration(DATA,filt_value):
    """
    Compute the number of crossings between the filtration value and the data. This function returns the amount of crossings between the filtration value 'filt_value' and the amount provided by data.

    Args:
        DATA (list or numpy.ndarray): Data array.
        filt_value (float): Filtration value.

    Returns:
        tuple: Tuple containing the indices of the crossings, signs of the crossings, and the total number of crossings.
    """

    Cross_indices=list()
    Cross_signs=list()
    Cross_number=0;

    # Iterate through the data to find crossings. If data is the evaluations of the function, it returns the amount of times and indices of when it crosses with y=filt_value
    for i in range(len(DATA)-1):
        if (np.abs(DATA[i])>filt_value and DATA[i+1]<filt_value) or  (DATA[i]>filt_value and np.abs(DATA[i+1])<filt_value):
            Cross_number += 1
            Cross_indices.append(i)
            Cross_signs.append(-1)
        elif (np.abs(DATA[i])<filt_value and DATA[i+1]>filt_value) or (DATA[i]<filt_value and np.abs(DATA[i+1])>filt_value):
            Cross_number += 1
            Cross_indices.append(i)
            Cross_signs.append(1)

    return Cross_indices, Cross_signs, Cross_number

def Parameter_FiltrationandSelection(rad_vals_ini,last_point_included=False,clip_value=300, min_of_min_filtration=20):
    """
    Perform curvature filtration and selection.

    Args:
        rad_vals_ini (numpy.ndarray): Initial array of curvature values.
        last_point_included (bool, optional): Flag indicating whether to include the last point. Defaults to False.
        clip_value (float, optional): Maximum value to clip curvature. Defaults to 125.

    Returns:
        list: List of indices representing the selected candidates.
    """

    # FILTRATION
    rad_vals_ini_original=np.copy(rad_vals_ini)
    rad_vals_ini=np.clip(rad_vals_ini, None, clip_value)
    i_displacement=int(0.1*len(rad_vals_ini))
    rad_vals=np.copy(rad_vals_ini[i_displacement:(len(rad_vals_ini)-i_displacement)])
    rad_vals_original=np.copy(rad_vals_ini[i_displacement:(len(rad_vals_ini)-i_displacement)])

    plt.figure()
    plt.plot(range(i_displacement, i_displacement+len(rad_vals)),rad_vals)
    plt.plot(range(i_displacement, i_displacement+len(rad_vals)),rad_vals,'bo')
    # plt.ylim(0, clip_value)  # Set the lower and upper limit of the y-axis
    # plt.ylim(0, 3000)  # Set the lower and upper limit of the y-axis

    # WORKING WITH RAD_VALS----------------------------------------------------------
    # DO BAR EVALUATION WITH FILTRATION
    max_rad=max(rad_vals) # previously np.mean(rad_vals[3:len(rad_vals)-3])
    min_rad=min(rad_vals) # previously rad_vals[3:len(rad_vals)-3])
    span=max_rad-min_rad

    max_rad2=max_rad+span/20.0
    min_rad2=min_rad-span/20.0

    Niter=1000
    All_filtration_candidates=list()
    All_filtration_signs=list()
    filt_values_list=list()
    Cross_number=0
    Cross_indices_old=[]
    for i in range(Niter):
        filt_value=float(i)/float(Niter)*(max_rad2-min_rad2)+min_rad2
        Cross_number_old=int(Cross_number)
        Cross_indices, Cross_signs, Cross_number = CurveFiltration(rad_vals,filt_value)
        ##print([filt_value,Cross_number,Cross_indices])

        if (Cross_number_old != Cross_number):
            Cross_indices_refeºrence=Cross_indices_old[:]
            #print([filt_value,Cross_number,Cross_indices, Cross_signs,Cross_indices_old])
            plt.plot([i_displacement,float(len(rad_vals))+i_displacement],[filt_value,filt_value],'--r')
            filt_values_list.append(filt_value)
            All_filtration_candidates.append(Cross_indices[:])
            All_filtration_signs.append(Cross_signs[:])
        Cross_indices_old=Cross_indices[:]

    #print(All_filtration_candidates)
    ##print(len(All_filtration_candidates))
    ##print(len(filt_values_list))
    #print(np.mean(rad_vals))
    #print(np.std(rad_vals))
    plt.xlabel('Trajectory index')
    plt.ylabel('Filtration value')
    plt.savefig('hard_traj_with_filtration.eps',format='eps')

# SELECTION OF CROSSCANDIDATES

    list_filt_values_list=(np.clip(filt_values_list[1:len(filt_values_list)-1], None, clip_value))
    exp_aux_filt=np.exp(list_filt_values_list)
    minimum_filtration=np.log(np.mean(exp_aux_filt)+2.0*np.std(exp_aux_filt))#+2*np.std(filt_values_list[1:len(filt_values_list)-1])
    mean_filtration=True
    if minimum_filtration==np.inf or np.isnan(minimum_filtration) or mean_filtration:
        minimum_filtration=np.mean(list_filt_values_list)+np.std(list_filt_values_list)
        # min_of_min_filtration=min_of_min_filtration # | 15 | 20
        minimum_filtration=max(minimum_filtration,min_of_min_filtration)
    else:
        pass
    # minimum_filtration=max(minimum_filtration_1,minimum_filtration_2)
    # minimum_filtration=minimum_filtration_1
    # minimum_filtration=2500
    # minimum_filtration=450

    print('effective_min_filtration:',minimum_filtration)
    print('i_displacement:', i_displacement)


    # We check crossings with the minimum filtration
    Cross_indices, Cross_signs, Cross_number = CurveFiltration(rad_vals,minimum_filtration)
    #print('Cross_indices',Cross_indices)
    ##print(Cross_signs)

    # print('Cross_indices_printed',np.array(Cross_indices))
    # print('Cross_signs',Cross_signs)

    NumberofCandidates=0
    CrossCandidates=list()
    rad_vals=rad_vals_original
    for k in range(0,len(Cross_indices)-1):
        ##print(k)
        # if (Cross_indices[k]>4 and Cross_indices[k]<len(Y_use)-4):
        if (Cross_indices[k]>0 and Cross_indices[k]<len(rad_vals)): #eliminate, contamplated before
            if Cross_signs[k] == 1 and Cross_signs[k+1] == -1:
                # Check if pair already exists:
                if (Cross_indices[k+1]-Cross_indices[k]==1):
                    Aux_candidate=[Cross_indices[k],Cross_indices[k+1]]
                else:
                    #find max and set it to the left. This is to prevent intervals with too many points.
                    # the highest point is set to be the cut
                    best_val=0
                    best_index=Cross_indices[k]
                    for i_best in range(Cross_indices[k],Cross_indices[k+1]):
                        ##print('fixing intervals')
                        ##print(i_best)
                        if (rad_vals[i_best]>best_val):
                            ##print([i_best,rad_vals[i_best]])
                            best_val=rad_vals[i_best]
                            best_index=i_best

                            # best_index=Cross_indices[k]

                    Aux_candidate=[best_index-1,best_index]
                Aux_candidate=[Aux_candidate[0]+i_displacement,Aux_candidate[1]+i_displacement]
                does_it_exist=0
                #check if it is already in the candidate list
                for i in range(0,len(CrossCandidates)):
                    if CrossCandidates[i] == Aux_candidate:
                        does_it_exist=1

                if does_it_exist==0:
                    #print('index rad vals',Aux_candidate)
                    CrossCandidates.append(Aux_candidate)
                    NumberofCandidates+=1

    # RETURNED TO RAD_VALS_INI------------------------------------------------

    # ADDING ABRUPT CHANGES?
    # # FILTRATGE PER MIN DE RADI DINS D'UN SEGMENTS - identifica linia recta i la divideix per la meitat en el sgement previ i següent
    # k_vals_ini=1/rad_vals_ini
    #
    # new_CrossCandidates=[]
    # ini_index_split=i_displacement
    # min_curvature=2.5
    # min_points_min_curvature=0.05*len(k_vals_ini)
    # max_mean_rad_vals=1
    # listsamecandidates=[]
    # for i, candidate in enumerate(CrossCandidates):
    #     final_index_split=candidate[1]
    #     k_vals_segment=k_vals_ini[ini_index_split:final_index_split]
    #     count=count_values_greater_than(min_curvature,k_vals_segment)
    #     rad_vals_segment=rad_vals_ini[ini_index_split:final_index_split]
    #     median_rad_vals=np.median(rad_vals_segment)
    #     #print('min_points_min_curvature',min_points_min_curvature)
    #     # if count>=min_points_min_curvature and median_rad_vals<=max_mean_rad_vals: #VARIABLE
    #     if count>=min_points_min_curvature:
    #         new_CrossCandidates.append(candidate)
    #         listsamecandidates.append(candidate[1])
    #     else:
    #         listsamecandidates.append(candidate[1])
    #         if len(new_CrossCandidates)!=0:
    #             new_CrossCandidates[-1]=[int(np.mean(listsamecandidates))-1,int(np.mean(listsamecandidates))]
    #         else:
    #             # new_CrossCandidates.append([int(np.mean(listsamecandidates))-1,int(np.mean(listsamecandidates))])
    #             pass
    #
    #     ini_index_split=candidate[1]
    # CrossCandidates=new_CrossCandidates

    # # FILTRATGE PER LONGITUT DE SEGMENT
    # new_CrossCandidates=[]
    # ini_index_split=0
    # min_segment=len(rad_vals_ini)/10 #variable=20
    # #print('aixo',CrossCandidates)
    # for i, candidate in enumerate(CrossCandidates):
    #     final_index_split=candidate[1]
    #     if abs(final_index_split-ini_index_split)>min_segment:
    #         new_CrossCandidates.append(candidate)
    #     ini_index_split=candidate[1]

    # CrossCandidates=new_CrossCandidates
    #print(Cross_indices)
    #print(CrossCandidates)
    #print(NumberofCandidates)
    #print(minimum_filtration)
    #print(CrossCandidates)

    #print('SPECIFIC RAD VALS',np.array(rad_vals_ini[20:41]))

    # Cross_indices=[0]

    new_CrossCandidates=[]
    for i, txt in enumerate(CrossCandidates):
        plt.annotate(txt, (txt[1],rad_vals_ini[txt[1]]))
        new_CrossCandidates.append(txt[1])
    CrossCandidates=new_CrossCandidates
    # print('CrossCandidates',CrossCandidates)
    # Cross_indices.append(len(rad_vals_ini))

    # plt.show()
    if last_point_included:
        CrossCandidates=np.append(CrossCandidates,len(rad_vals_ini))
    else:
        pass
    return CrossCandidates

def find_min_max_trajectory_points(trajectory):
    """
    Find the minimum and maximum points in a trajectory.

    Args:
        trajectory (numpy.ndarray): Trajectory points.

    Returns:
        tuple: Arrays containing the indices and values of minima, maxima, and all points.
    """

    min_points = []
    max_points = []
    total_points = []

    min_idx = []
    max_idx = []
    total_idx = []

    # Iterate through the trajectory points
    for i in range(1, len(trajectory) - 1):
        prev_point = trajectory[i - 1]
        current_point = trajectory[i]
        next_point = trajectory[i + 1]

        # Check if the current point is a minimum or maximum
        if (current_point[1] < prev_point[1] and current_point[1] < next_point[1]):
            min_points.append(trajectory[i][1])
            min_idx.append(i)
            total_points.append(trajectory[i][1])
            total_idx.append(i)
        elif (current_point[1] > prev_point[1] and current_point[1] > next_point[1]):
            max_points.append(trajectory[i][1])
            max_idx.append(i)
            total_points.append(trajectory[i][1])
            total_idx.append(i)

    min_array = np.column_stack((min_idx, min_points))
    max_array = np.column_stack((max_idx, max_points))
    total_array = np.column_stack((total_idx, total_points))

    return min_array, max_array, total_array

def calculate_differences(trajectory):
    """
    Calculate the differences between consecutive points in a trajectory.

    Args:
        trajectory (numpy.ndarray): Trajectory points.

    Returns:
        list: List of differences between consecutive points.
    """

    differences = []

    # Calculate the differences between consecutive points
    for i in range(1, len(trajectory)):
        diff = trajectory[i] - trajectory[i - 1]
        differences.append(diff)

    return differences

def trajectory_best_peaks(trajectory,delta='default',show=True):
    """
    Identify the best peaks in a trajectory.

    Args:
        trajectory (numpy.ndarray): Trajectory data.
        delta (float or str, optional): Minimum difference between peaks. Defaults to 'default'.
        show (bool, optional): Flag to display plots. Defaults to True.

    Returns:
        list: List containing arrays of the final total array, final min array, final max array, and final extra array.
    """

    i_displacement=int(0.1*len(trajectory))
    print(i_displacement)
    trajectory=trajectory[i_displacement:len(trajectory)-i_displacement,:]
    y_trajectory=trajectory[:,1]
    trajectory_idx=np.linspace(0, len(y_trajectory)-1, len(y_trajectory))
    min_array,max_array,total_array=find_min_max_trajectory_points(trajectory)

    #print('min_array',min_array)
    #print('max_array',max_array)

    min_idx=min_array[:,0]
    min_points=min_array[:,1]
    max_idx=max_array[:,0]
    max_points=max_array[:,1]
    extremas_idx=total_array[:,0]
    extremas_points=total_array[:,1]
    # adding last point
    extremas_idx=np.append(extremas_idx,trajectory_idx[-1])
    extremas_points=np.append(extremas_points,y_trajectory[-1])

    # print('min_idx',min_idx)
    # print('max_idx',max_idx)
    # if len(max_idx)!=0:
    #     last_max=max_points[0]
    #     last_max_idx=max_idx[0]
    #
    # if len(max_idx)!=0:
    #     last_min=min_points[0]
    #     last_min_idx=min_idx[0]

    last_max=y_trajectory[0]
    last_max_idx=0
    last_min=y_trajectory[0]
    last_min_idx=0


    final_min=[last_min]
    final_max=[last_max]

    final_min_idx=[last_min_idx]
    final_max_idx=[last_max_idx]

    if delta=='default':
        y_differences=calculate_differences(y_trajectory)
        delta=np.mean(y_trajectory)+np.std(y_trajectory)

        # total_array_list=(np.clip(total_array[1:len(total_array)-1], None, 75))
        # exp_aux_filt=np.exp(total_array_list)
        # min_filtration=np.log(np.mean(exp_aux_filt)+2.0*np.std(exp_aux_filt))

        # min_filtration=np.mean(y_trajectory)+np.std(y_trajectory)

        # delta=min_filtration

        # delta=0.2*(np.max(y_trajectory)-np.min(y_trajectory))

        #print('delta',delta)
        # delta=0.00001
    else:
        pass
    for i in range(len(extremas_idx)):
        if extremas_idx[i] in max_idx or ((i==len(extremas_idx)-1) and last_max_idx>last_min_idx):
            #print(extremas_idx[i])
            if abs(extremas_points[i]-final_min[-1])>=delta:
                #print('PASSED: delta step passed, current_delta=',abs(extremas_points[i]-final_min[-1]) )
                if last_max_idx<=last_min_idx: # if there is extrema between last_max
                    #print('PASSED: last_max_idx<last_min_idx')
                    last_max=extremas_points[i]
                    last_max_idx=extremas_idx[i]
                    final_max.append(extremas_points[i])
                    final_max_idx.append(extremas_idx[i])
                # elif extremas_points[i]>last_max and last_min_idx<last_max_idx:
                elif last_min_idx<last_max_idx and extremas_points[i]>last_max:
                    #print('PASSED: extremas_points[i]>last_max and last_min_idx<last_max_idx')
                    last_max=extremas_points[i]
                    last_max_idx=extremas_idx[i]
                    final_max[-1]=extremas_points[i]
                    final_max_idx[-1]=extremas_idx[i]
                else:
                    #print('NOT PASSED: none condition')
                    pass
            else:
                #print('NOT PASSED: delta>',abs(extremas_points[i]-final_min[-1]))
                pass

        elif extremas_idx[i] in min_idx or ((i==len(extremas_idx)-1) and last_min_idx>last_max_idx):
            if abs(extremas_points[i]-final_max[-1])>=delta:
                #print('PASSED:delta step passed')
                if last_min_idx<=last_max_idx:
                    #print('PASSED: last_max_idx<last_min_idx')
                    last_min=extremas_points[i]
                    last_min_idx=extremas_idx[i]
                    final_min.append(extremas_points[i])
                    final_min_idx.append(extremas_idx[i])
                elif last_max_idx<last_min_idx and extremas_points[i]<last_min:
                    #print('PASSED: extremas_points[i]>last_max and last_min_idx<last_max_idx')
                    last_min=extremas_points[i]
                    last_min_idx=extremas_idx[i]
                    final_min[-1]=extremas_points[i]
                    final_min_idx[-1]=extremas_idx[i]
                else:
                    #print('NOT PASSSED: none condition')
                    pass
            else:
                #print('NOT PASSED: delta>',abs(extremas_points[i]-final_min[-1]))
                pass

    final_min_idx=final_min_idx[1:]
    final_max_idx=final_max_idx[1:]
    final_min=final_min[1:]
    final_max=final_max[1:]

    final_min_array=np.column_stack((final_min_idx, final_min))
    final_max_array=np.column_stack((final_max_idx, final_max))
    final_total_array=np.concatenate((final_min_array, final_max_array),axis=0)
    index_sorted = np.argsort(final_total_array[:, 0])
    final_total_array = final_total_array[index_sorted]

    final_extra_array=None

    #adding last_point method=light (NOT only counts the last segment if it can be considered a segment by delta)
    last_point_included='last_extrema_ignored'

    if len(final_total_array)>0:
        if last_point_included=='last_extrema_included':
            if final_total_array[-1,0]==extremas_idx[-1]:
                pass
            else:
                final_extra_array=np.array([[extremas_idx[-1],extremas_points[-1]]])
                final_total_array=np.concatenate((final_total_array, final_extra_array),axis=0)

        elif last_point_included=='last_extrema_ignored':
            if final_total_array[-1,0]==extremas_idx[-1]:
                pass
            else:
                rows_to_remove = np.where(final_min_array[:, 0] == final_total_array[-1,0])[0]
                final_min_array = np.delete(final_min_array, rows_to_remove, axis=0)
                rows_to_remove = np.where(final_max_array[:, 0] == final_total_array[-1,0])[0]
                final_max_array = np.delete(final_max_array, rows_to_remove, axis=0)

                final_extra_array=np.array([[extremas_idx[-1],extremas_points[-1]]])
                final_total_array=np.concatenate((final_total_array, final_extra_array),axis=0)

    final_max_array[:,0]=final_max_array[:,0]+i_displacement
    final_min_array[:,0]=final_min_array[:,0]+i_displacement
    if final_extra_array is not None:
        final_extra_array[:,0]=final_extra_array[:,0]+i_displacement

    final_total_array[:,0]=final_total_array[:,0]+i_displacement
    final_total_idx=final_total_array[:,1]
    # print('total_array',final_total_array)

    if show:

        plt.figure('Initial')
        plt.plot(trajectory_idx+i_displacement, trajectory[:,1], label='Trajectory')
        plt.scatter(min_array[:,0]+i_displacement, min_array[:,1], color='red', label='Min Points')
        plt.scatter(max_array[:,0]+i_displacement, max_array[:,1], color='green', label='Max Points')
        for i,txt in enumerate(total_array):
            # plt.annotate([(round(txt[0],0),round(txt[1],2))], (txt[0],txt[1]))
            plt.annotate(txt[0]+i_displacement, (txt[0]+i_displacement,txt[1]))
        # Add labels and legend
        plt.title('Trajectory and Extrema Points')
        plt.legend()
        plt.grid(True)

        plt.figure('Final')
        plt.plot(trajectory_idx+i_displacement, trajectory[:,1], label='Trajectory')
        plt.scatter(final_min_array[:,0], final_min_array[:,1], color='red', label='Min Points')
        plt.scatter(final_max_array[:,0], final_max_array[:,1], color='green', label='Max Points')
        if final_extra_array is not None:
            plt.scatter(final_extra_array[:,0], final_extra_array[:,1], color='blue', label='Extra Points')
        # Add labels and legend
        plt.title('Trajectory and Extrema Points')
        plt.legend()
        plt.grid(True)

        plt.show()

    print('final_total_array',final_total_array)
    return [final_total_array,final_min_array,final_max_array,final_extra_array]

# 2.3 DISSIMILARITY RANKING ------------------------------------------------------------------------------------------------------

def find_next_index(trajectory, initial_index, target_distance=1):
    """
    Find the index of the next point in the trajectory that satisfies the target distance criterion.

    Args:
        trajectory (numpy.ndarray): Trajectory points.
        initial_index (int): Initial index in the trajectory.
        target_distance (float): Target distance to be covered. Defaults to 1.

    Returns:
        int: Index of the next point that satisfies the target distance criterion.
    """

    initial_point = trajectory[initial_index]
    cum_dist = 0

    # Iterate over the trajectory starting from the initial index
    for i in range(initial_index + 1, len(trajectory)):
        cum_dist += np.linalg.norm(np.array(trajectory[i + 1]) - np.array(trajectory[i]))
        if cum_dist >= target_distance:
            return i

    # If no index is found where the distance increases by the target distance, return the last index
    return len(trajectory)

def find_previous_index(trajectory, initial_index, target_distance=1):
    """
    Find the index of the previous point in the trajectory that satisfies the target distance criterion.

    Args:
        trajectory (numpy.ndarray): Trajectory points.
        initial_index (int): Initial index in the trajectory.
        target_distance (float): Target distance to be covered. Defaults to 1.

    Returns:
        int: Index of the previous point that satisfies the target distance criterion.
    """

    initial_point = trajectory[initial_index]
    cum_dist = 0

    # Iterate over the trajectory starting from the initial index
    for i in range(initial_index - 1, 0, -1):
        cum_dist += np.linalg.norm(np.array(trajectory[i - 1]) - np.array(trajectory[i]))
        if cum_dist >= target_distance:
            return i

    # If no index is found where the distance increases by the target distance, return 0
    return 0

def get_cumulative_distance(trajectory):
    """
    Calculate the cumulative distance traveled along the trajectory.

    Args:
        trajectory (numpy.ndarray): Trajectory points.

    Returns:
        tuple: Total distance traveled and array containing cumulative distances.
    """

    cumulative_array = [0]
    total_distance = 0

    for i in range(len(trajectory) - 1):
        total_distance += np.linalg.norm(np.array(trajectory[i + 1]) - np.array(trajectory[i]))
        cumulative_array.append(total_distance)

    return total_distance, np.array(cumulative_array)

def TCI_oneaxis(Matrix, axis=[1, 2, 3]):
    """
    Calculate the Trajectory Cumulative Index (TCI) along a specified axis.

    Args:
        Matrix (numpy.ndarray): Input matrix containing trajectory data.
        axis (list): List of axis indices to consider for TCI calculation. Defaults to [1, 2, 3].

    Returns:
        numpy.ndarray: Vector containing the normalized TCI values.
    """

    # Get the number of rows and columns in the input matrix
    num_rows, num_cols = np.shape(Matrix)

    # Extract the relevant columns based on the specified axis
    array_old = Matrix[:, axis]
    array_new = np.zeros(num_rows)

    dist_cumulative = 0

    # Calculate the cumulative distance along the specified axis
    if axis == [1, 2, 3]:
        for i in range(1, num_rows):
            dist = math.sqrt((array_old[i, 0] - array_old[i-1, 0])**2 +
                             (array_old[i, 1] - array_old[i-1, 1])**2 +
                             (array_old[i, 2] - array_old[i-1, 2])**2)
            dist_cumulative = dist_cumulative + dist
            array_new[i] = dist_cumulative

    # Normalize the cumulative distance to get the TCI
    dist_total = dist_cumulative
    array_new = array_new / dist_total

    Vector_TCI = array_new
    Matrix_TCI = np.copy(Matrix)
    Matrix_TCI = np.append(Matrix_TCI, np.array([array_new]).T, axis=1)

    return Vector_TCI

def interp_curve3D_time(Matrix_traj, array_time, total_t, num_points):
    """
    Interpolate a 3D trajectory over time.

    Args:
        Matrix_traj (numpy.ndarray): Input matrix containing the trajectory data.
        array_time (numpy.ndarray): Array of time values corresponding to the trajectory points.
        total_t (float): Total time duration for interpolation.
        num_points (int): Number of points for the interpolated trajectory.

    Returns:
        numpy.ndarray: Matrix containing the interpolated trajectory.
    """
    from scipy.interpolate import interp1d

    # Extract x, y, z coordinates from the trajectory matrix
    x = Matrix_traj[:, 0]
    y = Matrix_traj[:, 1]
    z = Matrix_traj[:, 2]

    t = array_time

    # Create interpolation functions for each coordinate
    interp_x = interp1d(t, x)
    interp_y = interp1d(t, y)
    interp_z = interp1d(t, z)

    # Generate new time values for the interpolation
    new_t = np.linspace(0, total_t, num_points)
    # new_t = np.arange(0, total_t + (total_t / num_points), total_t / num_points)

    # Interpolate the x, y, z coordinates
    new_x = interp_x(new_t)
    new_y = interp_y(new_t)
    new_z = interp_z(new_t)

    # Create the interpolated trajectory matrix
    Matrix_interp = np.array([new_t, new_x, new_y, new_z]).T

    # Check if the last time value is close to the original end time
    if (new_t[-1] - array_time[-1]) > -0.0001:
        Matrix_interp[-1, [1, 2, 3]] = Matrix_traj[-1, :]
    else:
        pass

    return Matrix_interp

def TCI_distance(A, B, show=False):
    """
    Calculate the Task Completion Index (TCI) distance between two trajectories A and B.

    Args:
        A (numpy.ndarray): First trajectory.
        B (numpy.ndarray): Second trajectory.
        show (bool): Whether to show the plot of the trajectories. Defaults to False.

    Returns:
        float: The TCI distance between A and B.
    """
    # Insert a column of zeros at the start of A and B
    A = np.insert(A, 0, np.zeros_like(A[:, 0]), axis=1)
    A_TCIvector = TCI_oneaxis(A)  # Calculate TCI vector for A
    A[:, 0] = A_TCIvector
    A_interp = interp_curve3D_time(A[:, 1:4], A[:, 0], total_t=1, num_points=25)

    B = np.insert(B, 0, np.zeros_like(B[:, 0]), axis=1)
    B_TCIvector = TCI_oneaxis(B)  # Calculate TCI vector for B
    B[:, 0] = B_TCIvector
    B_interp = interp_curve3D_time(B[:, 1:4], B[:, 0], total_t=1, num_points=25)

    # Calculate the Euclidean distance between the interpolated points of A and B
    distance_TCI = np.linalg.norm(A_interp - B_interp)

    return distance_TCI

def hausdorff_distance(A, B):
    """
    Calculate the Hausdorff distance between two sets of points.

    Args:
        A (numpy.ndarray): First set of points.
        B (numpy.ndarray): Second set of points.

    Returns:
        float: Hausdorff distance between A and B.
    """
    max_dist = 0
    for a in A:
        min_dist = np.inf
        for b in B:
            # Calculate Euclidean distance between point a and point b
            dist = np.linalg.norm(a - b)
            if dist < min_dist:
                min_dist = dist
                # b_min_dist = b  # Optional: store the point in B that is closest to a
        if min_dist > max_dist:
            max_dist = min_dist
            # a_max_dist = a  # Optional: store the point in A with the maximum minimum distance
            # ab_final = [a_max_dist, b_min_dist]  # Optional: store the pair of points

    h_final = max_dist
    return h_final

def discrete_frechet_distance(P, Q):
    """
    Calculate the discrete Fréchet distance between two curves.

    Args:
        P (list): First curve represented as a list of points.
        Q (list): Second curve represented as a list of points.

    Returns:
        float: Discrete Fréchet distance between P and Q.
    """
    n = len(P)
    m = len(Q)

    # Initialize the matrix to store distance calculations
    D = np.zeros((n, m))

    # Initialize the first row and column
    D[0][0] = np.linalg.norm(np.array(P[0]) - np.array(Q[0]))

    for i in range(1, n):
        D[i][0] = max(D[i-1][0], np.linalg.norm(np.array(P[i]) - np.array(Q[0])))

    for j in range(1, m):
        D[0][j] = max(D[0][j-1], np.linalg.norm(np.array(P[0]) - np.array(Q[j])))

    # Fill in the rest of the matrix
    for i in range(1, n):
        for j in range(1, m):
            D[i][j] = max(min(D[i-1][j], D[i-1][j-1], D[i][j-1]), np.linalg.norm(np.array(P[i]) - np.array(Q[j])))

    # The result is the bottom-right value of the matrix
    F_final = D[n-1][m-1]
    return F_final

def dynamic_time_warping(series1, series2, show=False):
    """
    Calculate the Dynamic Time Warping (DTW) distance between two time series.

    Args:
        series1 (list): First time series represented as a list of points.
        series2 (list): Second time series represented as a list of points.
        show (bool): Whether to plot the alignment result. Defaults to False.

    Returns:
        float: DTW distance between series1 and series2.
    """
    n = len(series1)
    m = len(series2)

    # Initialize the DTW matrix with infinity values
    dtw_matrix = np.zeros((n+1, m+1)) + np.inf
    dtw_matrix[0, 0] = 0

    # Compute DTW matrix
    for i in range(1, n+1):
        for j in range(1, m+1):
            cost = np.linalg.norm(np.array(series1[i-1]) - np.array(series2[j-1]))
            dtw_matrix[i, j] = cost + min(dtw_matrix[i-1, j], dtw_matrix[i, j-1], dtw_matrix[i-1, j-1])

    # Return the DTW distance
    dtw_final = dtw_matrix[n, m]

    if show:
        # Traceback to find optimal warping path starting from (0, 0)
        i = 0
        j = 0
        warping_path = [(i, j)]
        while i < n-1 or j < m-1:
            if i == n-1:
                j += 1
            elif j == m-1:
                i += 1
            else:
                min_index = np.argmin([dtw_matrix[i+1, j], dtw_matrix[i, j+1], dtw_matrix[i+1, j+1]])
                if min_index == 0:
                    i += 1
                elif min_index == 1:
                    j += 1
                else:
                    i += 1
                    j += 1
            warping_path.append((i, j))

        # Extract aligned series
        aligned_series1 = np.array([series1[i] for i, j in warping_path])
        aligned_series2 = np.array([series2[j] for i, j in warping_path])

        # initial_point = aligned_series2[0, :]
        # aligned_series1, Ttotal = translation_to_ini(initial_point, aligned_series1)
        # aligned_series2, Ttotal = translation_to_ini(initial_point, aligned_series2)

        # Plotting
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')

        # Plot original trajectories
        ax.plot([point[0] for point in series1], [point[1] for point in series1], [point[2] for point in series1], label='Series 1', color='blue')
        ax.plot([point[0] for point in series2], [point[1] for point in series2], [point[2] for point in series2], label='Series 2', color='red')

        # Plot aligned trajectories
        ax.plot([point[0] for point in aligned_series1], [point[1] for point in aligned_series1], [point[2] for point in aligned_series1], label='Aligned Series 1', linestyle='dashed', color='blue')
        ax.plot([point[0] for point in aligned_series2], [point[1] for point in aligned_series2], [point[2] for point in aligned_series2], label='Aligned Series 2', linestyle='dashed', color='red')

        # Plotting the difference
        diff = np.array(aligned_series1) - np.array(aligned_series2)
        for i in range(len(aligned_series1)):
            ax.plot([aligned_series1[i][0], aligned_series2[i][0]], [aligned_series1[i][1], aligned_series2[i][1]], [aligned_series1[i][2], aligned_series2[i][2]], color='green')

        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.legend()
        plt.show()
    else:
        pass

    return dtw_final

def get_distance_Matrix(SP_matrix, Cross_Ini_Indices, dissim_comparison_method, perc_index=0.05, perc_distance=0.05):
    """
    Compute the distance matrix using different comparison methods.

    Args:
        SP_matrix (numpy.ndarray): Matrix of trajectory points.
        Cross_Ini_Indices (list): List of initial indices for segments.
        dissim_comparison_method (str): Method for comparison ('until_next_segment', 'indices_before_and_after', 'dist_before_and_after').
        perc_index (float): Percentage for index-based comparison. Defaults to 0.05.
        perc_distance (float): Percentage for distance-based comparison. Defaults to 0.05.

    Returns:
        tuple: Distance matrices for Hausdorff, Frechet, DTW, and TCI.
    """
    # Initialize matrices for storing distances
    H_segments_matrix = np.zeros((len(Cross_Ini_Indices), SP_matrix.shape[1]))
    DF_segments_matrix = np.zeros((len(Cross_Ini_Indices), SP_matrix.shape[1]))
    DTW_segments_matrix = np.zeros((len(Cross_Ini_Indices), SP_matrix.shape[1]))
    TCI_segments_matrix = np.zeros((len(Cross_Ini_Indices), SP_matrix.shape[1]))

    for i_Index, Index in enumerate(Cross_Ini_Indices):
        if dissim_comparison_method == 'until_next_segment':
            current_Index = int(Index)
            prev_Index = int(Cross_Ini_Indices[i_Index - 1])
            next_Index = int(Cross_Ini_Indices[i_Index + 1])

        elif dissim_comparison_method == 'indices_before_and_after':
            current_Index = int(Index)
            prev_Index = int(current_Index - perc_index * len(SP_matrix))
            if prev_Index < 0:
                prev_Index = 0

            next_Index = int(current_Index + perc_index * len(SP_matrix))
            if next_Index > len(SP_matrix):
                next_Index = len(SP_matrix)

        elif dissim_comparison_method == 'dist_before_and_after':
            cumulative_distance_all, _ = get_cumulative_distance(SP_matrix[:, 1:])
            target_distance = perc_distance * cumulative_distance_all
            # print('target_distance', target_distance)
            current_Index = int(Index)

            prev_Index = find_previous_index(SP_matrix[:, 1:], current_Index, target_distance=target_distance)
            if prev_Index < 0:
                prev_Index = 0

            next_Index = find_next_index(SP_matrix[:, 1:], current_Index, target_distance=target_distance)
            if next_Index > len(SP_matrix):
                next_Index = len(SP_matrix)
        # print('prev_Index', prev_Index)
        # print('next_Index', next_Index)
        prev_K_segment = SP_matrix[prev_Index:current_Index + 1, :]
        next_K_segment = SP_matrix[current_Index:next_Index + 1, :]

        # for k_col in range(1, SP_matrix.shape[1]):
        A = np.copy(prev_K_segment[:, 1:4])
        B = np.copy(next_K_segment[:, 1:4])

        initial_point = B[0, :]
        A, Ttotal = translation_to_ini(initial_point, A)
        B, Ttotal = translation_to_ini(initial_point, B)

        # Prepare A and B for TCI distance calculation
        A = np.insert(A, 0, np.zeros_like(A[:, 0]), axis=1)
        A_TCIvector = TCI_oneaxis(A)  # Calculate TCI vector for A
        A[:, 0] = A_TCIvector
        A_interp = interp_curve3D_time(A[:, 1:4], A[:, 0], total_t=1, num_points=25)

        B = np.insert(B, 0, np.zeros_like(B[:, 0]), axis=1)
        B_TCIvector = TCI_oneaxis(B)  # Calculate TCI vector for B
        B[:, 0] = B_TCIvector
        B_interp = interp_curve3D_time(B[:, 1:4], B[:, 0], total_t=1, num_points=25)

        A = A_interp[:, 1:]
        B = B_interp[:, 1:]


        # # B = np.flip(B, axis=0)
        # plt.plot(A[:,0], A[:,1], label='Trajectory 1')
        # plt.plot(B[:,0], B[:,1], label='Trajectory 2')
        # plt.show()

        # Calculate different distance measures
        h_final=hausdorff_distance(A, B)
        H_segments_matrix[i_Index,1:4]=h_final

        f_final=discrete_frechet_distance(A, B)
        DF_segments_matrix[i_Index,1:4]=f_final

        dtw_final=dynamic_time_warping(A, B)
        DTW_segments_matrix[i_Index,1:4]=dtw_final
        # DTW_segments_matrix[i_Index,1:4]=dtw_final

        # from dtw import dtw
        # print('A',A)
        # print('B',B)
        # alignment = dtw(A, B)
        # dtw_final=alignment.distance

        # tci_final=TCI_distance(A, B,show=True)
        # TCI_segments_matrix[i_Index,1:4]=tci_final

    H_segments_matrix=H_segments_matrix[:,[0,1]]
    DF_segments_matrix=DF_segments_matrix[:,[0,1]]
    DTW_segments_matrix=DTW_segments_matrix[:,[0,1]]
    return H_segments_matrix, DF_segments_matrix, DTW_segments_matrix

def apply_min_segment(H_segments_matrix, method='min_dist', min_segment=(100 / 10), min_dist=10, last_total_index=100, cumulative_array=None):
    """
    Apply minimum segment length or distance criterion to determine valid segments.

    Args:
        H_segments_matrix (numpy.ndarray): Matrix of segment distances.
        method (str): Criterion method ('min_time', 'min_segment', 'min_distance', 'min_dist').
        min_segment (float): Minimum segment length. Defaults to (100 / 10).
        min_dist (float): Minimum segment distance. Defaults to 10.
        last_total_index (int): Last index of the total trajectory. Defaults to 100.
        cumulative_array (numpy.ndarray): Cumulative distance array. Required for distance-based methods.

    Returns:
        list: List of valid segment indices.
    """
    # Initialize lists for new cross candidates and their indices
    new_CrossCandidates = [0]
    new_CrossCandidates_idx = [0]
    ini_index_split = 0

    # Loop through each candidate in the segment matrix
    for i, candidate in enumerate(np.append(H_segments_matrix[:, 0], last_total_index)):
        final_index_split = candidate

        # Determine the condition based on the selected method
        if method == 'min_time' or method == 'min_segment':
            result_condition = abs(final_index_split - ini_index_split)
            min_condition = min_segment
            condition = result_condition > min_condition
        elif method == 'min_distance' or method == 'min_dist':
            result_condition = abs(cumulative_array[int(final_index_split)] - cumulative_array[int(ini_index_split)])
            print('result_condition', result_condition)
            min_condition = min_dist
            condition = result_condition > min_condition
        else:
            pass

        # Append candidate if condition is met, otherwise handle discarding
        if condition:
            new_CrossCandidates.append(candidate)
            new_CrossCandidates_idx.append(i)
            print(f'SEGMENT {int(ini_index_split)}-{int(final_index_split)} accepted: {result_condition}>{min_condition}')
        else:
            print(f'SEGMENT {int(ini_index_split)}-{int(final_index_split)} discarded: {result_condition}<{min_condition}')
            if i == len((H_segments_matrix[:, 0])):
                new_CrossCandidates[-1] = candidate
                new_CrossCandidates_idx[-1] = i
            elif new_CrossCandidates_idx[-1] == 0:
                pass
            else:
                if H_segments_matrix[i, 1] > H_segments_matrix[new_CrossCandidates_idx[-1], 1]:
                    new_CrossCandidates[-1] = candidate
                    new_CrossCandidates_idx[-1] = i
                else:
                    pass

        # Update initial index for next segment
        ini_index_split = new_CrossCandidates[-1]

    # Return the final list of valid cross candidates
    CrossCandidates = new_CrossCandidates_idx[1:-1]

    return CrossCandidates

def nms_3_neighborhood_supression(data):
    """
    Apply 3-neighborhood suppression to a list of data points.

    Args:
        data (list): List of data points.

    Returns:
        list: Indices of the suppressed data points.
    """
    # Initialize result list and index
    result = []
    i = 1

    # Iterate through data points
    while i + 1 < len(data):
        if data[i] > data[i + 1]:
            if data[i] >= data[i - 1]:
                result.append(i)
        else:
            i += 1
            while i + 1 < len(data) and data[i] <= data[i + 1]:
                i += 1
            if i + 1 < len(data):
                result.append(i)
        i += 2

    return result

def get_segments_from_indices(Trajectory_Matrix, Cross_Indices, last_point_included=False):
    """
    Extract trajectory segments based on given indices.

    Args:
        Trajectory_Matrix (numpy.ndarray): Matrix of trajectory points.
        Cross_Indices (list): List of indices indicating segment boundaries.
        last_point_included (bool): Whether to include the last point in the final segment. Defaults to False.

    Returns:
        list: List of trajectory segments.
    """
    # Initialize list for trajectory segments
    Trajectory_Segments_list = []
    ini_index_split = 0

    # Loop through cross indices to create segments
    for i, Cross_Ini_Index in enumerate(Cross_Indices):
        final_index_split = int(Cross_Ini_Index) + 1
        Trajectory_Segment = Trajectory_Matrix[ini_index_split:final_index_split, :]
        Trajectory_Segments_list.append(Trajectory_Segment)
        ini_index_split = final_index_split

    # Handle inclusion of the last point in the final segment
    if last_point_included:
        pass
    else:
        Trajectory_Segment = Trajectory_Matrix[ini_index_split:len(Trajectory_Matrix) + 1, :]
        Trajectory_Segments_list.append(Trajectory_Segment)

    return Trajectory_Segments_list


def plot_trajectories_split(trajectories_list, title='Segmented 3D trajectory', show=True, plot_indices=False):
    """
    Plot multiple segmented 3D trajectories.

    Args:
        trajectories_list (list): List of trajectories to plot.
        title (str): Title of the plot. Defaults to 'Segmented 3D trajectory'.
        show (bool): Whether to show the plot. Defaults to True.
        plot_indices (bool): Whether to plot indices on the trajectory. Defaults to False.
    """

    trajectories = trajectories_list

    # List of colors to assign to each trajectory
    colors = ['r', 'g', 'b', 'c', 'm', 'y', 'k']

    # Create the 3D plot
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')

    change_point_index = -1

    # Iterate over trajectories and plot each one with a different color
    for i, trajectory in enumerate(trajectories):
        color = colors[i % len(colors)]  # Select a color from the list
        x, y, z = zip(*trajectory)
        ax.plot(x, y, z, color=color, label=f'Trajectory {i + 1}')

        change_point_index = change_point_index + len(trajectory)
        if plot_indices:
            ax.text(x[-1], y[-1], z[-1], str(change_point_index))

    # Set legend, title, and labels
    ax.legend()
    ax.set_title(title)
    ax.set_xlabel('X-axis')
    ax.set_ylabel('Y-axis')
    ax.set_zlabel('Z-axis')
    ax.set_xlim([-2, 2])
    ax.set_ylim([-2, 2])
    ax.set_zlim([-2, 2])

    # Show the plot
    plt.grid(True)

    if show:
        plt.show()
    else:
        pass

def plot_trajectory_byaxis(Matrix, time, suffix="", auto="", folder_name=""):
    """
    Plot trajectory data by axis over time.

    Args:
        Matrix (numpy.ndarray): Trajectory matrix with x, y, z coordinates.
        time (float): Total time for the trajectory.
        suffix (str): Suffix for the plot title. Defaults to "".
        auto (str): Whether to save the plot automatically. Defaults to "".
        folder_name (str): Path for saving the plot. Defaults to "".
    """
    num_rows = Matrix.shape[0]

    # Plot 1: X-axis
    fig = plt.figure('Trajectory' + suffix)
    x1 = np.linspace(0, time, num_rows)
    y1 = Matrix[:, 0]

    plt.subplot(1, 3, 1)
    plt.plot(x1, y1)
    plt.title("Trajectory (x-axis)")
    plt.ylabel('x')
    plt.xlabel('Time [s]')

    # Plot 2: Y-axis
    x2 = np.linspace(0, time, num_rows)
    y2 = Matrix[:, 1]

    plt.subplot(1, 3, 2)
    plt.plot(x2, y2)
    plt.title("Trajectory (y-axis)")
    plt.xlabel('Time [s]')
    plt.ylabel('y')

    for i, txt in enumerate(x2):
        plt.annotate(i, (x2[i], y2[i]))

    # Plot 3: Z-axis
    x3 = np.linspace(0, time, num_rows)
    y3 = Matrix[:, 2]

    plt.subplot(1, 3, 3)
    plt.plot(x3, y3)
    plt.title("Trajectory (z-axis)")
    plt.ylabel('z')
    plt.xlabel('Time [s]')

    plt.suptitle(suffix[1:])

    if auto == "auto":
        plt.subplots_adjust(left=0.1, bottom=0.1, right=0.9, top=0.9, wspace=0.4, hspace=0.4)
        fig.set_size_inches((14, 8.5), forward=False)
        fig.savefig("../data/" + folder_name + "/figures/" + 'Trajectory' + suffix + '.png', dpi=500)
        print('Trajectory saved')

    else:
        plt.subplots_adjust(left=0.1, bottom=0.1, right=0.9, top=0.9, wspace=0.4, hspace=0.4)

def save_cross_indices(number_list, file_name):
    """
    Save a list of cross indices to a file.

    Args:
        number_list (list): List of numbers to save.
        file_name (str): Name of the file to save the numbers to.
    """
    string_list = [str(number) for number in number_list]
    comma_separated_string = ', '.join(string_list)
    with open(file_name, 'w') as file:
        file.write(comma_separated_string)

def save_cross_indices_transcriptions(number_list, file_name):
    """
    Save cross index transcriptions to a file.

    Args:
        number_list (list): List of cross indices.
        file_name (str): Name of the file to save the transcriptions to.
    """
    with open(file_name, 'w') as file:
        for i in range(len(number_list) - 1):
            file.write(f"{number_list[i]} {number_list[i + 1] - 1}\n")



"""
This section contains all the funtions used on the file: trajectories_recognition_letters_test.py" <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
"""

# 3.2 DEXEME LEARNING ------------------------------------------------------------------------------------------------------

def translation_to_ini(pini1, Matrix2):
    """
    Translate the second trajectory Matrix2 to align with the initial point of the first trajectory.

    Args:
        pini1 (numpy.ndarray): Initial point of the first trajectory.
        Matrix2 (numpy.ndarray): Second trajectory matrix.

    Returns:
        numpy.ndarray: Translated Matrix2.
    """
    num_rows2, num_cols2 = np.shape(Matrix2)

    # Initial position of Matrix2
    pini2 = Matrix2[0, [0, 1, 2]]

    # Translation by equaling the initial point
    pdiffer = pini2 - pini1
    Matrixdiffer = np.full((num_rows2, 3), pdiffer)
    Matrix2[:, [0, 1, 2]] = Matrix2[:, [0, 1, 2]] - Matrixdiffer

    return Matrix2, pdiffer

def get_PCbase(Matrix,key_axis=1,mode=1): #Matrix2
    """
    Calculate the principal components matrix.

    Args:
        Matrix (numpy.ndarray): Input matrix.
        key_axis (int, optional): Axis to consider as key. Defaults to 1.
        mode (int or str, optional): Mode of operation. Defaults to 1.

    Returns:
        PCbase (numpy.ndarray): Principal components matrix
    """

    num_rows, num_cols = np.shape(Matrix)

    # SVD
    U, S, V_transpose=np.linalg.svd(Matrix)

    # Origin
    origin=np.array([0,0,0])

    if mode==1:

        # W1
        #Obtaining vector w1
        pini= Matrix[0,0:3]
        pfin= Matrix[num_rows-1,0:3]
        w1=pfin-pini
        w1 = w1/np.linalg.norm(w1)

        # W2
        # Plane formed by normal w1 and point=(x1plane,y1plane)
        normal_w1=w1

        # Plane formed by vectors v1_svd and v2_svd
        normal_svd1svd2=np.cross(V_transpose[0],V_transpose[1])

        # Line from intersection of planes
        w2=(np.cross(normal_w1,normal_svd1svd2))
        w2 = w2/np.linalg.norm(w2)
        w3=(np.cross(w1,w2))
        w3 = w3/np.linalg.norm(w3)

        # Principal Components Matrix
        PCbase=np.transpose(np.array([w1,w2,w3]))
        #print(PCbase)

        # Correction of signs if necessary
        Rbase=np.linalg.inv(PCbase)
        Matrix2in1=np.transpose(np.dot(Rbase,np.transpose(Matrix)))
        if np.mean(Matrix2in1[:,key_axis])<0:
            w2=-w2
            w3=-w3
        else:
            pass
    elif mode=='PCA':
        w1,w2,w3 = V_transpose
        w1 = w1/np.linalg.norm(w1)
        w2 = w2/np.linalg.norm(w1)
        w3 = w3/np.linalg.norm(w1)

        PCbase=np.transpose(np.array([w1,w2,w3]))
        #print(PCbase)

        Rbase=np.linalg.inv(PCbase)
        Matrix2in1=np.transpose(np.dot(Rbase,np.transpose(Matrix)))

        if np.mean(Matrix2in1[:,0])<0:
            w1=-w1
            w3=-w3
        else:
            pass

        if np.mean(Matrix2in1[:,1])<0:
            w2=-w2
            w3=-w3
        else:
            pass

    elif mode==2:
        # NOT FINISHED: REVIEW IT BEFORE USING IT
        # W1
        #Obtaining vector w1
        pini= Matrix[0,0:3]
        pfin= Matrix[num_rows-1,0:3]
        w1=pfin-pini
        w1[2]=0 # MAL!
        w1 = w1/np.linalg.norm(w1)

        # W2
        # Plane formed by normal w1 and point=(x1plane,y1plane)
        normal_w1=w1

        # Plane formed by vectors v1_svd and v2_svd
        normal_svd1svd2=np.cross(V_transpose[0],V_transpose[1])

        # Line from intersection of planes

        # PER MAX, MAX SENTIT POSITIU DE Y
        w2=(np.cross(normal_w1,normal_svd1svd2))
        w2 = w2/np.linalg.norm(w2)
        w2=-w2
        w3=(np.cross(w1,w2)) #REVISAR PQ -1
        w3 = w3/np.linalg.norm(w3)

        # Principal Components Matrix
        PCbase=np.transpose(np.array([w1,w2,w3]))

        # Correction of signs if necessary
        Rbase=np.linalg.inv(PCbase)
        Matrix2in1=np.transpose(np.dot(Rbase,np.transpose(Matrix)))
        if np.mean(Matrix2in1[:,key_axis])<0:
            w2=-w2
            w3=-w3
        else:
            pass

    elif mode==3:
        # NOT FINISHED: REVIEW IT BEFORE USING IT
        # W1
        #Obtaining vector w1
        pini= Matrix[0,0:3]
        pfin= Matrix[num_rows-1,0:3]
        w1=pfin-pini
        w1[2]=0 # MAL!
        w1 = w1/np.linalg.norm(w1)

        # W2
        # Plane formed by normal w1 and point=(x1plane,y1plane)
        normal_w1=w1

        # Plane formed by vectors v1_svd and v2_svd
        normal_svd1svd2=np.cross(V_transpose[0],V_transpose[1])

        # Line from intersection of planes
        w2=(np.cross(normal_w1,normal_svd1svd2))
        w2[0]=0
        w2[1]=0
        w2[2]=1
        w2 = w2/np.linalg.norm(w2)
        w3=(np.cross(w1,w2)) #REVISAR PQ -1
        w3 = w3/np.linalg.norm(w3)

        # Principal Components Matrix
        PCbase=np.transpose(np.array([w1,w2,w3]))

        # Correction of signs if necessary
        Rbase=np.linalg.inv(PCbase)
        Matrix2in1=np.transpose(np.dot(Rbase,np.transpose(Matrix)))
        if np.mean(Matrix2in1[:,key_axis])<0:
            w2=-w2
            w3=-w3
        else:
            pass
    PCbase=np.transpose(np.array([w1,w2,w3]))

    return PCbase

def get_Rbase(PCbase):
    """
    Calculate the rotation matrix based on the principal components matrix.

    Args:
        PCbase (numpy.ndarray): Principal components matrix.

    Returns:
        numpy.ndarray: Rotation matrix.
    """
    #[C]=[R]*[PCbase] --> [R]=[C]*inv[PCbase]

    Rbase=np.linalg.inv(PCbase)
    #Rbase=np.dot(Orginbase, np.linalg.inv(PCbase)) #si es decideix, s'han de canviar coses

    #Rotation matrix with an angle
    # rotation_angle=140
    # Rbase = np.array([
    #     [np.cos(rotation_angle), -np.sin(rotation_angle), 0],
    #     [np.sin(rotation_angle), np.cos(rotation_angle), 0],
    #     [0, 0, 1]
    # ])
    return Rbase

def get_matrix2in1(Matrix2, Rbase):
    """
    Transform the coordinates of Matrix2 using the provided rotation matrix.

    Args:
        Matrix2 (numpy.ndarray): Matrix representing the second trajectory.
        Rbase (numpy.ndarray): Rotation matrix.

    Returns:
        numpy.ndarray: Transformed Matrix2.
    """
    Matrix2in1 = np.transpose(np.dot(Rbase, np.transpose(Matrix2)))
    return Matrix2in1

def Rmatrix_to_eulerangles(R_matrix):
    """
    Convert a rotation matrix to Euler angles (roll, pitch, yaw).

    Args:
        R_matrix (numpy.ndarray): Rotation matrix.

    Returns:
        numpy.ndarray: Euler angles in radians.
    """
    rotation = Rotation.from_matrix(R_matrix)
    euler_angles = rotation.as_euler('xyz')  # Euler angles (ROLL-PITCH-YAW) in radians
    euler_angles = np.array(euler_angles)

    return euler_angles

def eulerangles_to_Rmatrix(euler_angles):
    """
    Convert Euler angles (roll, pitch, yaw) to a rotation matrix.

    Args:
        euler_angles (numpy.ndarray): Euler angles in radians.

    Returns:
        numpy.ndarray: Rotation matrix.
    """
    rotation = Rotation.from_euler('xyz', euler_angles)
    rotation_matrix = rotation.as_matrix()
    rotation_matrix = np.array(rotation_matrix)

    return rotation_matrix

def scale_trajectories_x(total_reference_vector, Matrix2):
    """
    Scale the x-coordinates of Matrix2 based on a reference vector.

    Args:
        total_reference_vector (numpy.ndarray): Reference vector for scaling.
        Matrix2 (numpy.ndarray): Matrix representing the trajectory.

    Returns:
        numpy.ndarray: Scaled Matrix2.
    """
    w1 = total_reference_vector
    w2 = Matrix2[-1, :] - Matrix2[1, :]
    ratio_scale_x = w1[0] / w2[0]
    Matrix2scaled = ratio_scale_x * Matrix2
    return Matrix2scaled

def get_area_2d(points):
    """
    Calculate the area of a 2D polygon defined by points.

    Args:
        points (numpy.ndarray): Array of 2D points defining the polygon.

    Returns:
        float: Area of the polygon.
    """
    n = points.shape[0]
    area = 0.0
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]  # The next point in the list (if it's the last one, take the first one)
        area += (x1 * y2 - x2 * y1)
    return abs(area) / 2.0

def flatten_list(lst):
    """
    Flatten a nested list.

    Args:
        lst (list): Nested list to be flattened.

    Returns:
        list: Flattened list.
    """
    for i, item in enumerate(lst):
        if isinstance(item, list):
            lst[i] = flatten_list(item)
        elif isinstance(item, np.ndarray):
            lst[i] = item.tolist()
        else:
            lst[i] = item
    return lst

def save_lists_to_file(file_path, list):
    """
    Save lists to a file.

    Args:
        file_path (str): Path to the file.
        list (list): List to be saved.
    """
    with open(file_path, 'w') as txt_file:
        txt_file.write(str(list))

"""
This section contains all the funtions used on the file: trajectories_paramsplotting_letters_test.py"<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
"""

def load_lists_from_file(file_path):
    loaded_lists = []
    with open(file_path, 'r') as txt_file:
        for line in txt_file:
            lst = eval(line)
            loaded_lists.append(lst)
    return loaded_lists

"""
This section contains all the funtions used on the file: trajectories_clustering_letters_test.py"<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
"""

# 3.2.2 GMMs CLUSTERING ------------------------------------------------------------------------------------------------------
def get_clustering(num_clusters=5,filename_Params='Matrix_Params.csv',filename_labels='Matrix_Labels.csv',return_clusters=False, return_all=False,grouping=False,gmm=None,show=False, remove_strings=False):

    """
    Perform clustering analysis on input data.

    Args:
    num_clusters (int, optional): Number of clusters. Defaults to 5.
    filename_Params (str, optional): File name for parameters. Defaults to 'Matrix_Params.csv'.
    filename_labels (str, optional): File name for labels. Defaults to 'Matrix_Labels.csv'.
    return_clusters (bool, optional): Flag to return clusters. Defaults to False.
    return_all (bool, optional): Flag to return all results. Defaults to False.
    grouping (bool, optional): Flag to enable grouping. Defaults to False.
    gmm (GaussianMixture, optional): Gaussian mixture model. Defaults to None.
    show (bool, optional): Flag to show plots. Defaults to False.
    remove_strings (bool, optional): Flag to remove specified strings. Defaults to False.

    Returns:
    Any: Matrix results or specified outputs based on input arguments.
    """
    # Load data
    Matrix_labels=get_matrix_all(rel_path="../data/",filename=filename_labels,delimiter="",strings=True)
    Matrix_Params=get_matrix_all(rel_path="../data/",filename=filename_Params,delimiter=",")
    Matrix_Params=Matrix_Params[:,2:]

     # Remove specified strings if required
    if remove_strings:
        # remove_strings = ['M4','M6','K6','K10','A9','A4','A7','A6']
        # Find indices of rows where the first column matches the specified strings
        first_letters = np.array([s[:-2] for s in Matrix_labels])
        indices_to_remove = np.where(np.isin(first_letters, remove_strings))

        Matrix_labels = np.delete(Matrix_labels, indices_to_remove, axis=0)
        Matrix_Params = np.delete(Matrix_Params, indices_to_remove, axis=0)
    else:
        pass

    # Initialize Gaussian Mixture Model if not provided
    if gmm is None:
        gmm = GaussianMixture(n_components=num_clusters, covariance_type='full',tol=1e-10,init_params='kmeans',random_state=0)
        # gmm = GaussianMixtureModel_Manual(n_components=6)
        gmm=gmm.fit(Matrix_Params)
    else:
        # predicted by gmm
        gmm=gmm

    # Predict clusters
    clusters= gmm.predict(Matrix_Params)
    clusters = [chr(cluster + 97) for cluster in clusters]
    clusters_unique=np.sort(np.unique(clusters))
    probs = gmm.predict_proba(Matrix_Params)
    probs = np.round(probs, decimals=8)

    # # Display the cluster labels for each sample
    # for i in range(len(Matrix_Params)):
    #     Name_i=Matrix_labels[i]
    #     print(f"Muestra {Name_i} está en el cluster {clusters[i]}")

    # Combine labels with clusters
    labels_clusters=np.column_stack((Matrix_labels,clusters))
    lettersegment=np.array([word.split('_')[0]+"_"+word[-6] + word[-1] for word in Matrix_labels])
    letter=np.array([word[0] for word in Matrix_labels])

    labels_lettersegment_clusters = np.column_stack((Matrix_labels,lettersegment,clusters))
    labels_lettersegment_clusters_probs = np.column_stack((Matrix_labels,lettersegment,clusters,probs))
    # print('labels_lettersegment_clusters_probs',labels_lettersegment_clusters_probs)

    Matrix_Results=labels_lettersegment_clusters_probs
    dictionary_array=[]

    # Perform grouping if required
    if grouping:
        # grouping_by_clusters=True
        grouping_by_subtask=True
        sorted_indices_lettersegment = np.argsort(Matrix_Results[:, 1])
        Matrix_Results = Matrix_Results[sorted_indices_lettersegment]
        assignment_matrix=Matrix_Results

        # Get unique adjectives present in the second column
        if grouping_by_subtask:
            unique_adjectives = np.unique(assignment_matrix[:, 1])
        else:
            unique_adjectives = np.unique(assignment_matrix[:, 2]) #by clusters

        # Create separate matrices for each adjective and store them in a list
        separate_matrices = []
        for adjective in unique_adjectives:
            if grouping_by_subtask:
                submatrix = assignment_matrix[assignment_matrix[:, 1] == adjective]
            else:
                submatrix = assignment_matrix[assignment_matrix[:, 2] == adjective]
            separate_matrices.append(submatrix)

        # Calculate the percentage of numbers that are in the same cluster of each submatrix
        effectiveness_array=[]
        dictionary_make=True
        for i, submatrix in enumerate(separate_matrices):
            unique_numbers1, counts1 = np.unique(submatrix[:, 1], return_counts=True)
            unique_numbers2, counts2 = np.unique(submatrix[:, 2], return_counts=True)
            relative_max_count = np.max(counts2)/len(submatrix)
            effectiveness_array.append(relative_max_count)
            if dictionary_make:
                # Find the most repeated value in each column
                most_repeated_column1 = unique_numbers1[np.argmax(counts1)]
                most_repeated_column2 = unique_numbers2[np.argmax(counts2)]
                dictionary_array.append([most_repeated_column1,most_repeated_column2])

        # Print separate matrices
        for i, submatrix in enumerate(separate_matrices):
            if grouping=='yes_but_not_print':
                pass
            else:
                print(f"Matrix for the adjective '{unique_adjectives[i]}':")
                print(submatrix)
                print(f"Effectiveness:{effectiveness_array[i]} \n")
        effectiveness_mean=np.mean(effectiveness_array)
        Resultado2=np.mean(effectiveness_array)*len(labels_clusters)
        if grouping=='yes_but_not_print':
            pass
        else:
            print(f"Total Effectiveness:{effectiveness_mean} - aprox:{int(Resultado2)}/{len(labels_clusters)} \n")

    # Display plots if required
    if show:
        clusters=clusters
        # Visualizing data and clusters in 3D
        fig1 = plt.figure('Size and Area')
        fig2 = plt.figure('Size and Shape')
        fig3 = plt.figure('Orientation, Shape and Area')

        ax1 = fig1.add_subplot(111, projection='3d')
        ax2 = fig2.add_subplot(111, projection='3d')
        ax3 = fig3.add_subplot(111, projection='3d')

        # Add scatter points for each cluster
        for cluster in clusters_unique:
            boolean_list = [item == cluster for item in clusters]
            ax1.scatter(Matrix_Params[boolean_list, 1], Matrix_Params[boolean_list, 2], Matrix_Params[boolean_list, 4], label=f'CLU{cluster}')

        # Add scatter points for each cluster
        for cluster in clusters_unique:
            boolean_list = [item == cluster for item in clusters]
            ax2.scatter(Matrix_Params[boolean_list, 1], Matrix_Params[boolean_list, 2], Matrix_Params[boolean_list, 3], label=f'CLU{cluster}')

        # Add scatter points for each cluster
        for cluster in clusters_unique:
            boolean_list = [item == cluster for item in clusters]
            ax3.scatter(Matrix_Params[boolean_list, 0], Matrix_Params[boolean_list, 3], Matrix_Params[boolean_list, 4], label=f'CLU{cluster}')

        # ax1.scatter(Matrix_Params[:, 1], Matrix_Params[:, 2], Matrix_Params[:, 4], c=clusters, cmap='viridis')
        # ax2.scatter(Matrix_Params[:, 1], Matrix_Params[:, 2], Matrix_Params[:, 3], c=clusters, cmap='viridis')
        # ax3.scatter(Matrix_Params[:, 0], Matrix_Params[:, 3], Matrix_Params[:, 4], label=clusters_unique, c=clusters, cmap='viridis')

        ax1.set_xlabel('Lx')
        ax1.set_ylabel('Ly')
        ax1.set_zlabel('A')
        ax1.legend()

        ax2.set_xlabel('Lx')
        ax2.set_ylabel('Ly')
        ax2.set_zlabel('Mx')
        ax2.legend()

        ax3.set_xlabel('Theta')
        ax3.set_ylabel('Mx')
        ax3.set_zlabel('A')
        ax3.legend()


        plt.show()
        # X=np.array([Theta,Lx,Ly,Mx,A])

    # Return results based on input arguments
    if return_all and grouping and dictionary_make:
        return Matrix_Results, clusters_unique, gmm, dictionary_array, effectiveness_mean
    elif return_all:
        return Matrix_Results, clusters_unique, gmm
    elif return_clusters:
        return Matrix_Results, clusters_unique
    else:
        return Matrix_Results

# 3.2.4 CLUSTER-TO-CLUSTER SIMILARITY ------------------------------------------------------------------------------------------------------

def kl_divergence_multivariate_gaussian(A, a, B, b):
    """
    Calculate the Kullback-Leibler divergence between two multivariate Gaussian distributions.

    Parameters:
        A (numpy.ndarray): Covariance matrix of the first Gaussian distribution.
        a (numpy.ndarray): Mean vector of the first Gaussian distribution.
        B (numpy.ndarray): Covariance matrix of the second Gaussian distribution.
        b (numpy.ndarray): Mean vector of the second Gaussian distribution.

    Returns:
        float: KL divergence value.
    """
    n = len(a)  # Dimensionality of the distributions

    # Determinants of covariance matrices
    det_A = np.linalg.det(A)
    det_B = np.linalg.det(B)

    # Trace of the product of the inverse of B and A
    trace_term = np.trace(np.linalg.inv(B) @ A)

    # Mahalanobis distance term
    mahalanobis_term = (b - a) @ np.linalg.inv(B) @ (b - a)

    # KL divergence calculation
    kl_divergence = (np.log(det_B / det_A) + trace_term + mahalanobis_term - n)/2

    return kl_divergence

def compute_kl_divergence_all_clusters(covariances, means, normalize=True):
    """
    Compute the KL divergence between covariance matrices of all pairs of clusters.

    Args:
        covariances (list of numpy.ndarray): List of covariance matrices for each cluster.
        means (list of numpy.ndarray): List of mean vectors for each cluster.
        normalize (bool, optional): Whether to normalize the resulting KL divergence matrix. Default is True.

    Returns:
        numpy.ndarray: 2D array containing KL divergence values.
    """
    num_clusters = len(covariances)
    kl_divergences = np.zeros((num_clusters, num_clusters))

    for i in range(num_clusters):
        for j in range(num_clusters):
            if j != i:
                kl_divergences[i, j] = kl_divergence_multivariate_gaussian(
                    covariances[i], means[i], covariances[j], means[j]
                )
            # KL divergence is symmetric, so we set the symmetric elements as well
            # kl_divergences[j, i] = kl_divergences[i, j]

    if normalize:
        # Normalize the matrix
        total_max = np.max(kl_divergences)
        normalized_kl_divergences = kl_divergences / total_max
        # total_sum = np.sum(kl_divergences)
        # normalized_kl_divergences = kl_divergences / total_sum
        return normalized_kl_divergences

    return kl_divergences


def distance_to_probability(distance_matrix):
    """
    Convert a distance matrix to a probability matrix.

    Args:
        distance_matrix (numpy.ndarray): Distance matrix.

    Returns:
        numpy.ndarray: Probability matrix.
    """
    # Convert distances to similarities using negative exponentiation
    similarities = np.exp(-distance_matrix)

    # Convert similarities to probabilities for each cluster
    probabilities = similarities / np.sum(similarities, axis=1, keepdims=True)
    # probabilities=similarities
    # probabilities = 1-similarities

    return probabilities

# 3.3.1 SURGEME VOCABULARY AND DICTIONARY DEFINITION ------------------------------------------------------------------------------------------------------
def group_by_first_letter(data):
    """
    Group strings by their first letter and concatenate the second letter of each string.

    Args:
        data (list of str): List of strings.

    Returns:
        dict: Dictionary where keys are the first letters of strings and values are concatenated second letters.
    """
    grouped_letters = {}

    for string in data:
        first_char = string[0][:-1]  # Get the last character of the first position of the string
        second_letter = string[1][0]    # Get the second letter of the string
        if first_char in grouped_letters:
            grouped_letters[first_char] += second_letter
        else:
            grouped_letters[first_char] = second_letter

    return grouped_letters


# 3.3.2 SURGEME CLASSIFICATION ------------------------------------------------------------------------------------------------------

def levenshtein_distance_with_annotations(str1, str0, prob_matrix=None, labels=None, ins_ini_cost=1, delet_ini_cost=1, subst_ini_cost=1, return_changes=False):
    """
    Compute the Levenshtein distance between two strings with annotations.

    Args:
        str1 (str): First string.
        str0 (str): Second string.
        prob_matrix (pandas.DataFrame, optional): Probability matrix for substitution costs. Defaults to None.
        labels (list, optional): List of labels. Defaults to None.
        ins_ini_cost (int, optional): Insertion cost. Defaults to 1.
        delet_ini_cost (int, optional): Deletion cost. Defaults to 1.
        subst_ini_cost (int, optional): Substitution cost. Defaults to 1.
        return_changes (bool, optional): Flag to return the list of changes. Defaults to False.

    Returns:
        tuple: Tuple containing the Levenshtein distance and, optionally, the list of changes.
    """

    m = len(str1)
    n = len(str0)
    changes_list=[]

    # Initialize a matrix to store the edit distances
    dp = [[0 for _ in range(n + 1)] for _ in range(m + 1)]
    # Initialize a matrix to store the operations
    ops = [['' for _ in range(n + 1)] for _ in range(m + 1)]

    # Initialize the first row and column with values from 0 to m and 0 to n respectively
    for i in range(m + 1):
        dp[i][0] = i
        ops[i][0] = 'D' if i > 0 else ''
    for j in range(n + 1):
        dp[0][j] = j
        ops[0][j] = 'I' if j > 0 else ''

    # Fill the matrix using dynamic programming to compute edit distances
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            # Characters don't match, choose minimum cost among insertion, deletion, or substitution
            cost_ins = dp[i][j - 1] + 1 * ins_ini_cost
            cost_del = dp[i - 1][j] + 1 * delet_ini_cost
            if prob_matrix is not None:
                if labels is not None:
                    cost_sub = dp[i - 1][j - 1] + (1 - float(prob_matrix.loc[labels[i - 1]][str0[j - 1]])) * subst_ini_cost
                else:
                    cost_sub = dp[i - 1][j - 1] + (1 - float(prob_matrix.loc[str1[i - 1]][str0[j - 1]])) * subst_ini_cost
            else:
                cost_sub = dp[i - 1][j - 1] + int(str1[i - 1] != str0[j - 1]) * subst_ini_cost

            costs_array = [cost_ins, cost_del, cost_sub]
            min_value = min(costs_array)
            dp[i][j] = min_value

            # Update the operations matrix
            if min_value == cost_ins:
                ops[i][j] = 'I'
            elif min_value == cost_del:
                ops[i][j] = 'D'
            else:
                ops[i][j] = 'S' if str1[i - 1] != str0[j - 1] else ''

    # Backtrack to get the sequence of operations
    i, j = m, n
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ops[i][j] == 'S':
            changes_list.append(('S', str1[i - 1], str0[j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and ops[i][j] == 'D':
            changes_list.append(('D', str1[i - 1], ''))
            i -= 1
        elif j > 0 and ops[i][j] == 'I':
            changes_list.append(('I', '', str0[j - 1]))
            j -= 1
        elif i > 0 and j > 0 and ops[i][j] == '':
            i -= 1
            j -= 1

    # Reverse the list to get the changes in correct order
    changes_list.reverse()

    # Return the edit distance between the strings and the list of changes
    if return_changes:
        return dp[m][n], changes_list
    else:
        return dp[m][n]


def estimate_word(input_seq, dictionary, prob_matrix, labels, return_changes=True):
    """
    Estimate the closest word in the dictionary to the input sequence based on Levenshtein distance.

    Args:
        input_seq (str): Input sequence.
        dictionary (list of str): List of candidate words.
        prob_matrix (pandas.DataFrame): Probability matrix for substitution costs.
        labels (list): List of labels.
        return_changes (bool, optional): Flag to return the list of changes. Defaults to True.

    Returns:
        str: Closest word in the dictionary to the input sequence.
    """

    input_length = len(input_seq)
    changes_list_list=[]

    # Filter dictionary to words with similar length to input sequence
    filtering=False
    if filtering:
        candidate_words = [word for word in dictionary if abs(len(word) - input_length) <= 2]
    else:
        candidate_words=dictionary

    # Calculate Levenshtein distance between input sequence and each candidate word
    distances = [(word,)+(levenshtein_distance_with_annotations(input_seq, word, prob_matrix, labels, return_changes=return_changes)) for word in candidate_words]
    # print('distances \n',distances)

    # Sort candidates by distance
    sorted_candidates = sorted(distances, key=lambda x: x[1])
    print('Sorted_candidates:\n',sorted_candidates)
    # Return top candidate
    return sorted_candidates[0][0]

def find_key_by_value(dictionary, target_value):
    """
    Find the key in a dictionary corresponding to a given value.

    Args:
        dictionary (dict): Input dictionary.
        target_value: Value to search for in the dictionary.

    Returns:
        Any: Key corresponding to the target value, or None if the value is not found.
    """
    for key, value in dictionary.items():
        if value == target_value:
            return key
    return None  # If value is not found
