import numpy as np

import mujoco
import mimoEnv.envs.mimo_env as me
from perla.control.eef_point import EEFPoint
from perla.control.utils import IndexGetter
from perla.control.utils import JointGroup
from perla.control.forcefield import XField

from typing import Dict, List, Optional
from numpy.typing import NDArray
from functools import cached_property, partial

def safe_invert(A, rcond=1e-6):
	if abs(np.linalg.det(A)) >= rcond:
		return np.linalg.inv(A)
	else:
		return np.linalg.pinv(A, rcond=rcond)

def regularized_invert(A, lam = 1e-3):
	return np.linalg.inv(A + lam * np.eye(A.shape[0]))
	
Inv = safe_invert
RegInv = regularized_invert

def operational_inertiaMatrix_from_configurational(Omega, A):
	"""
	Returns the pseudo-inertia matrix of the robot in task space, 
	given the **inverse** inertia matrix in configuration space and the task jacobian.

	Args:
		Omega (np.NDArray): the **inverse** inertia matrix in joint space
		A (np.NDArray): the Jacobian (or analogous) matrix
	Returns:
		Lambd (np.NDArray): the pseudo-inertia in task space
	"""

	return Inv(A @ Omega @ A.T )

	
def regularized_operational_inertiaMatrix_from_configurational(Omega, A, lam_max=0.05, sigma_thresh=0.05):
	"""
	Returns the pseudo-inertia matrix of the robot in task space, 
	given the **inverse** inertia matrix in configuration space and the task jacobian.
	"""
	L_inv = A @ Omega @ A.T
	lam = adaptive_lam(L_inv, lam_max, sigma_thresh)

	return RegInv(L_inv, lam**2)

Lambd = operational_inertiaMatrix_from_configurational
RegLambd = 	regularized_operational_inertiaMatrix_from_configurational

def crux(A, Omega):
	r"""
	Q_0 = I
	Q__i = Q_{i-1} * (I - (J_i^T Q_{i-1})*(J_i^T Q_{i-1})^(T+))


	See: https://www.roboticsproceedings.org/rss07/p31.pdf, 
		[1] Khatib, Oussama. "A unified approach for motion and force control of robot manipulators: 
		The operational space formulation." IEEE Journal on Robotics and Automation 3.1 (1987): 43-53.
		[2] Mistry, Michael, and Ludovic Righetti. "Operational space control of constrained and 
		underactuated systems." (2012).

	Return $J^{+} := M^{-1} \times J \times (J \times M^{-1} \times J^{t})^{-1}$ , "dynamically consistent generalized inverse"
	- J is the Jacobian of the end-effector (or, generally, task jacobian)

	- M is the inertia matrix of the robot in the configuration space
	"""
	return Omega @ A.T @ RegLambd(Omega, A)

def cruxT(A, Omega):
	"""Avoid unnecessary computation when the Transpose of the inverse is needed."""
	return  RegLambd(Omega, A) @ A @ Omega

def adaptive_lam(Lambda_inv, lam_max=0.05, sigma_thresh=0.05):
    sigma_min = np.linalg.eigvalsh(Lambda_inv)[0]  # smallest eigenvalue, Lambda_inv is symmetric PSD
    if sigma_min >= sigma_thresh:
        return 0.0
    return lam_max * (1 - sigma_min/sigma_thresh)**2

dynamically_consistent_generalized_inverse = crux
Khatib = crux

class Task:
	"""The definition of a Task in Task Priority algoritm"""

	def __init__(self, fields: List[XField] | XField):

		self.fields = fields if isinstance(fields, list) else list(fields)

	def __call__(self, eef: EEFPoint, qvel: Optional[NDArray] = None):
		"""Returns the total force desired at an EEF under the effect of all the
		fields of this task.

		Args:
			eef (EEFPoint): the frame of the End Effector
			qvel (np.NDArray): the joint velocity of the whole body
		"""
		
		effect = np.zeros(6)

		for field in self.fields:
				effect += field(eef.point, qvel)
		return effect


class _Controller:
	"""The generic class implementing the Task Priority control paradigm.
	"""
	
	def __init__(self, env: me.MIMoEnv, *args, **kwargs):

		self.data = env.data
		self.model = env.model

		self.actuators = env.mimo_actuators

		self._indexes = self._set_indexes()

		self.ranges = self.model.actuator_ctrlrange[self._indexes['actuator_ids']]

	def _set_indexes(self):
		raise NotImplementedError

	def _step(self, qact = None, Q = None, M = None):
		raise NotImplementedError
	
	def _clip_ctrl(self, ctrl):
		ctrl[self._indexes['actuator_ids']] = np.clip(ctrl[self._indexes['actuator_ids']], self.ranges[:,0], self.ranges[:,1])
		return ctrl

	def step(self, qact = None):
		"""Generates the control signal given an external torque applied to the actuators.

		Calls an internal, implementation-dependent, `_step` function for the actual computation.
		Args:
			qact (np.NDArray | None): an external force to consider during control (e.g. gravity, torque from other controllers)
		Returns:
			ctrl (np.NDArray): the control signal, with the same dimensionality as the number of actuators
		"""

		# Null Space
		Q = np.eye(self.model.nv)

		# Inertia matrix
		M = np.zeros((self.model.nv, self.model.nv))
		mujoco.mj_fullM(self.model, M, self.data.qM)

		y, Q = self._step(qact, Q, M)

		# Control
		ctrl = np.zeros((self.model.nu), dtype=np.float64) # control signal without uncontrolled joints
		ctrl[self._indexes['actuator_ids']] = y[self._indexes['dof_ids']] # control signal
		ctrl = self._clip_ctrl(ctrl)

		return ctrl

	
class TaskController(_Controller):
	"""A general class that is meant to represents all the controllers acting on a smaller group of all available actuators."""
	
	def __init__(self, env: me.MIMoEnv, subtree_type: str, check_constraints: bool = True, *args, **kwargs):

		self.subtree_type = subtree_type
		self.check_constraints = check_constraints

		super().__init__(env, *args, **kwargs)

	def _set_indexes(self):
		"""Return only the actuator (and joint) indexes belonging to the subtree specified in the init.
		"""
		
		return IndexGetter(self.model)(subtree_type=self.subtree_type, check_constraints=self.check_constraints)
		

class IDController(TaskController):
	"""The controller generating the driving signal using the Jacobian linearization for Inverse Dynamics. 

	Each IDController instance is designed to satisfy only one Task.
	"""

	def __init__(self, env: me.MIMoEnv, task: Task, eef: EEFPoint, subtree_type: str, use_underactuation = False, *args, **kwargs):
		"""
		Args:
			env (MujocoEnv): the environment
			task (Task): the task to satisfy
			eef (EEFPoint): the End Effector the task applies to
			substree_type (str): a group of joints to control. See the `IndexGetter` definition for available groups.
			use_underactuation (bool): whether to control **only** the joints specified by the `subtree_type`, 
				shrinking all matrices to only represent those. Avoids using information from the whole body for control and
				effectively moves each group/limb independently. Reducing the matrices size however helps with the stability
				of the solutions. 
		"""

		super().__init__(env, subtree_type)
		
		self.task = task
		self.eef = eef

		self.err = np.empty((0))
		self.task_jac = np.empty((0))
		

		self.UA = np.eye(self.model.nv)
		self.UA[self._indexes['dof_ids'],self._indexes['dof_ids']] = 0

		self.gears = np.ones(self.model.nv) # NOTE: consider the gear of unactuated joints as 1
		self.gears[self._indexes['dof_ids']] = self.model.actuator_gear[self._indexes["actuator_ids"], 0]

		self.use_UA = use_underactuation

		# the matrix of the controlled joints
		self.U = np.eye(self.model.nv) - self.UA if self.use_UA else np.eye(self.model.nv)

		# define the indexes used to access the reduced matrices from the whole-body ones, and vice-versa
		if self.use_UA:
			self.red_rc = np.s_[np.ix_(self._indexes['dof_ids'], self._indexes['dof_ids'])]
			self.red_c 	= np.s_[:, self._indexes['dof_ids']]
			self.red_r 	= np.s_[self._indexes['dof_ids']]
			
		else:
			self.red_rc = np.s_[:,:]
			self.red_c 	= np.s_[:,:]
			self.red_r 	= np.s_[:]


	def _step(self, qact = None, Q = None, M = None):
		"""Computes the control and updates Null Space.

		Args:
			qact (np.NDArray): external torques (e.g. from previous tasks)
			Q (np.NDArray): existing Null Space (e.g. from previous tasks)
			M (np.NDArray): current inertia matrix in joint space

		Returns:
			y (np.NDArray): the control signal satisfying this task in the existing Null Space
			Q (np.NDArray): the new Null Space of this task combined with the existing one
		"""
		
		y = qact # control signal

		## ---- Field effects ---- ##
		out_y, out_Q = self.solve_task(y, Q, M)

		y[self.red_r] 	= out_y
		Q[self.red_rc] 	= out_Q

		return y, Q
	
	def solve_task(self, y, Q, M):
		"""Computes the torques necessary to generate the desired forces at the EEF.

		The desired force is obtained by finding the effect of the Task on the controlled EEF.
		The formulation by Khatib, defining the pseudo-inverse minimizing the kinetic energy of the system,
		is used here (see the `crux` method definition for more). 
		
		Args:
			qact (np.NDArray): external torques (e.g. from previous tasks)
			Q (np.NDArray): existing Null Space (e.g. from previous tasks)
			M (np.NDArray): current inertia matrix in joint space
		Returns:
			y (np.NDArray): the control signal satisfying this task in the existing Null Space
			Q (np.NDArray): the new Null Space of this task combined with the existing one
		"""
		
		F = self.task(self.eef, self.data.qvel) # get force in SE(3) space
		J = self.eef.point.jac

		# reduce the matrices to controlled joints only if `use_underactuation`
		M = M[self.red_rc]
		Q = Q[self.red_rc]
		J = J[self.red_c]
		y = y[self.red_r]

		M_inv = RegInv(M)

		J_invT 	= cruxT(J, M_inv) 	# J^{T#}_k
		J_s_inv = J_invT @ Q		# J^{T#}_k Q_{k-1}
		# IMPORTANT: note the use of M and not M^{-1} here, as this is the dual
		# problem of the one solved by the original Khatib formulation
		J_s 	= crux(J_s_inv, M) 	# (J^{T#}_k Q_{k-1})^{#} 

		# Math formulation:
		# rho_k = rho_{k-1} + Q_{k-1}(J^{T#}_k Q)^{#} (F_k - J^{T#}rho_{k-1})
		y = y + Q @ J_s @ (F - J_invT @ y)
		Q = Q @ (np.eye(Q.shape[0]) - J_s @ J_s_inv)

		return y, Q

	def __repr__(self):
		return f"IKController({self.eef}) || subtree: {self.subtree_type}"

class NoiseGenerator:
	def __call__(self):
		pass
class GaussianNoiseGenerator(NoiseGenerator):
	def __init__(self, ranges: NDArray,  noise_var: float, noise_lambda: float = 1.0) -> None:
		self.nv = noise_var

		self.stds = (ranges[:,1] - ranges[:,0]) / 6 # assume gaussian with limits = 3*std
		self.mus = (ranges[:,1] + ranges[:,0]) / 2
		self._lambda = noise_lambda

		self.prev_noise = np.zeros_like(self.mus)

	def sample(self):
		return self.nv * self.stds * np.random.randn(len(self.mus)) + self.mus
	
	def __call__(self):
		noise = self._lambda * self.sample() + (1-self._lambda)*self.prev_noise
		self.prev_noise = noise
		return noise
	
class SpikeNoiseGenerator(NoiseGenerator):
	
	def __init__(self, ranges: NDArray, spike_chance=0.1, spike_size=1):
		self.p = spike_chance
		self.spike_size = spike_size
		self.maxs = ranges[:,1]
		self.mins = ranges[:,0]

	def __call__(self):
		out = np.zeros_like(self.maxs)

		if np.random.uniform() < self.p:
			idx = np.random.choice(len(self.maxs))
			spikes = self.maxs if np.random.choice(2) else self.mins
			out[idx] = self.spike_size*spikes[idx]

		return out

class NoisyIDController(IDController):

	def __init__(self, env: me.MIMoEnv, task: Task, eef: EEFPoint, subtree_type: str, use_underactuation: bool, noise_generator: NoiseGenerator, *args, **kwargs):
		super().__init__(env, task, eef, subtree_type, use_underactuation, *args, **kwargs)
		self.noise_gen = noise_generator(self.model.actuator_ctrlrange[self._indexes['actuator_ids']])

	def _step(self, qact = None, Q = None, M = None):
		y, Q = super()._step(qact, Q, M)
		y[self._indexes['dof_ids']] += self.noise_gen()
		return y, Q

class NoiseController(TaskController):

	def __init__(self, env: me.MIMoEnv, subtree_type: str, noise_generator: NoiseGenerator, *args, **kwargs):

		super().__init__(env, subtree_type)
		self.noise_gen = noise_generator(self.model.actuator_ctrlrange[self._indexes['actuator_ids']])

	def _step(self, qact = None, Q = None, m = None):
		y = qact
		y[self._indexes['dof_ids']] += self.noise_gen()
		return y, Q
	
class JointController(_Controller):
	"""A controller in joint space to steer towards preferred joint angles."""

	DEFAULT_CTRL_PARAMS = {
		'kp': 0.0,
		'kd': 0.0,
		'pow': 0.0,
		's': 1.0,
		'min': 0,
		'max': np.inf,
		'thresh': 1e-6
	}

	def __init__(self, env: me.MIMoEnv, target_posture: Dict[str, float], control_params: Dict[str, Dict[str, float]], *args, **kwargs):
		self.target_posture = target_posture
		
		super().__init__(env)
		self.inv_map = None


		self.set_pose(target_posture)

		assert self._indexes['dof_ids'].shape[0] == self.tgt_pose.shape[0], \
			f"Mismatch between target pose {self.tgt_pose.shape[0]} and number of joints {self._indexes['dof_ids'].shape[0]}."

		self.ctrl_params = self.DEFAULT_CTRL_PARAMS
		self.set_control_params(control_params)


		self.gain_func = None
		self._update_ctrl()

		#self.gears = self.model.actuator_gear[self._indexes["actuator_ids"], 0]
		
		self.UA = np.eye(self.model.nv)
		self.UA[self._indexes['dof_ids'],self._indexes['dof_ids']] = 0

	def _set_indexes(self):
		return IndexGetter(self.model)(joint_list=self.target_posture.keys())

	
	def set_target(self, target_posture: Dict[str, float], control_params: Dict[str, Dict[str, float]] | Dict[str, NDArray]):
		self.set_pose(target_posture)
		self.set_control_params(control_params)
		self._update_ctrl()

	def set_pose(self, target_posture: Dict[str, float]):
		"""Set the target pose."""

		self.target_posture = target_posture

		self._indexes = IndexGetter(self.model)(joint_list=target_posture.keys())
		self.tgt_pose = np.empty(self._indexes['dof_ids'].shape[0], dtype=np.float64)
		self.inv_map = {}

		# always make sure to keep order consistent between tgt_pose and INdexGetter
		for i, jnt_name in enumerate(self._indexes['joint_names']):
			self.tgt_pose[i] = target_posture[jnt_name]
			self.inv_map[jnt_name] = i


	def set_control_params(self, params: Dict):
		# params keys are supposed to be entries for IndexGetter
		
		self.ctrl_params = {k: val*np.ones_like(self._indexes['joint_ids']) for k, val in self.DEFAULT_CTRL_PARAMS.items()}

		# a dict in which each element has size [nu], so that ctrl_params[key][i] for key in {kp, kd, ...} 
		# returns the full PD params for joint 'i'

		for joint_group in params.keys():
			_idxs = IndexGetter(self.model)(subtree_type=joint_group)
			if _idxs is None: # deal with potentially extra parameters
				continue

			for jnt_name in _idxs['joint_names']:
				_i = self.inv_map.get(jnt_name, None)
				if _i is None: continue

				for p_type, p_value in filter(lambda kv: kv[0] in self.DEFAULT_CTRL_PARAMS, params[joint_group].items()):
					
					self.ctrl_params[p_type][_i] = p_value

	def _update_ctrl(self):
		kp = self.ctrl_params['kp'] # [nu,]
		kd = self.ctrl_params['kd'] # [nu,]
		pow = self.ctrl_params['pow'] # [nu,]
		s = self.ctrl_params['s'] # [nu,]
		min = self.ctrl_params['min'] # [nu,]
		max = self.ctrl_params['max'] # [nu,]
		thresh = self.ctrl_params['thresh'] # [nu,]

		# Being now a vector operation I cannot use a different
		# function only for those entries that have min and max
		# as None
		#if min is None and max is None:
		#	magnitude = lambda x: (x/s)**pow
		#else:
		#	if max is None: max = np.inf
		#	if min is None: min = 0.0

		magnitude = lambda x: np.clip((x/s)**pow, min, max)
		
		#_f = (lambda x : (-1)**(x<0)) if pow % 2 == 0 else (lambda x: 1)
		_f = (lambda x : ((-1)**(x<0))**(1 - (pow % 2)))

		def pd_critical(x: NDArray, v: NDArray, M: NDArray) -> NDArray:
			group_dofs = self._indexes["dof_ids"]
			M_group = M[np.ix_(group_dofs, group_dofs)]

			#return kp * _f(x) *  magnitude(x) - kd * np.diag(M_group) * v
			reg_kd = kd * 2 * np.sqrt(kp * np.diag(M_group))
			return kp * x - reg_kd * v

		def func(x: NDArray, v: NDArray, M: NDArray) -> NDArray:

			x[np.abs(x) < thresh] = 0

			return kp * _f(x) *  magnitude(x) - kd * v
		
		self.gain_func = pd_critical
	
	def _step(self, qact: NDArray, Q: NDArray, M: NDArray):
		
		err = self.tgt_pose - self.data.qpos[self._indexes['q_ids']]
		qvel = self.data.qvel[self._indexes['dof_ids']]

		tau = qact.copy()
		tau[self._indexes['dof_ids']] = self.gain_func(err, qvel, M)

		# control signal
		y = qact + Q @ (tau - qact)
		Q = np.zeros_like(Q)

		return y, Q

	
	def __repr__(self) -> str:
		return f"JointController || subtree: {self._indexes['joint_names']})"
	
class MultiController(TaskController):
	"""A single controller orchestrating multiple controllers, each operating on an EEF.
	
	The control signal is obtained by running each controller as a separate task priority level,
	with the order of insertion in this MultiController dictating the hierarchy.
	"""
	
	def __init__(self, env: me.MIMoEnv, gravity_compensation_on: bool = True):
		super().__init__(env, 'anything', False)
		self.controllers: List[_Controller] = []
		self.env = env

		self.gears = np.ones(self.env.model.nv) # NOTE: consider the gear of unactuated joints as 1
		self.gears[self._indexes['dof_ids']] = self.env.model.actuator_gear[self.env.mimo_actuators, 0]

		self.get_init_qact = lambda : np.zeros(self.model.nv)
		self.is_gravity_compensation_on = gravity_compensation_on

		if self.is_gravity_compensation_on:
			self.get_init_qact = lambda : self.data.qfrc_bias /self.gears

		self._default_Q = np.zeros((self.model.nv, self.model.nv))
		self._default_Q[self._indexes['dof_ids'],self._indexes['dof_ids']] = 1

	def add_controller(self, subtree_type, eef: Optional[EEFPoint]=None, fields=None, controller_kwargs: Dict = {}):
		"""Add a new IDController (or subclass of) to the queue.
		
		The correct controller and the relative Task are generated from the function parameters.
		"""

		_is_gaussian_noise 	= controller_kwargs.get('noise_var', 0) 	> 0
		_is_spike_noise 	= controller_kwargs.get('spike_chance', 0) 	> 0

		if not((eef is not None and fields is not None) or _is_gaussian_noise or _is_spike_noise > 0):
			raise ValueError("Expected either a frame and fields or noise parameters.")

		if _is_gaussian_noise:
			controller_kwargs['noise_generator'] = partial(GaussianNoiseGenerator, noise_var=controller_kwargs['noise_var'], noise_lambda=controller_kwargs.get('noise_lambda', 1))

		elif _is_spike_noise:
			controller_kwargs['noise_generator'] = partial(SpikeNoiseGenerator, spike_chance=controller_kwargs['spike_chance'], spike_size=controller_kwargs.get('spike_size', 1))


		if eef is None or fields is None:
			CType = NoiseController
			eef = None
			task = None
		else:
			task = Task(fields)

			CType = IDController if not(_is_gaussian_noise or _is_spike_noise) else NoisyIDController

		controller = CType(env=self.env, subtree_type=subtree_type, task=task, eef=eef, **controller_kwargs)
		self.controllers.append(controller)

	def add_joint_controller(self, target_posture: Dict[str, float], control_params: Dict = {}):
		"""Add a JointController to the queue."""

		controller = JointController(self.env, target_posture=target_posture, control_params=control_params)
		self.controllers.append(controller)

	def step(self, qact = None):
		qact = qact if qact is not None else self.get_init_qact()
		Q = self._default_Q.copy()

		M = np.zeros((self.model.nv, self.model.nv))
		mujoco.mj_fullM(self.model, M, self.data.qM)

		y, Q = self._step(qact, Q, M)
		
		ctrl = np.zeros((self.model.nu), dtype=np.float64) # control signal without uncontrolled joints
		ctrl[self._indexes['actuator_ids']] = y[self._indexes['dof_ids']] # control signal

		ctrl = self._clip_ctrl(ctrl)

		return ctrl


	def _step(self, qact = None, Q = None, M = None):
		"""
		Step all the controllers and sum their outputs.

		NOTE: by passing the desired torque generated by the previous controller to the next one, 
		we take into consideration the previous contributions for the generation of the current one,
		resulting in better coordination (otherwise each controller would be blind to what the others
		did in the meantime, effectively lagging behind). 
		"""
		
		y = qact

		for i, cntrlr in enumerate(self.controllers):

			y, Q = cntrlr._step(y, Q, M)

		return y, Q

	@cached_property
	def active_joints(self):
		"""Return the DoFs controlled by the individual controllers"""

		tot_jgroup: JointGroup = {
			'joint_names': np.array([], dtype=np.int32),
			'joint_ids': np.array([], dtype=np.int32),
			'actuator_names': np.array([], dtype=np.int32),
			'actuator_ids': np.array([], dtype=np.int32),
			'dof_ids': np.array([], dtype=np.int32),
			'q_ids': np.array([], dtype=np.int32),
		}

		for cntrlr in self.controllers:
			jgroup = cntrlr._indexes


			tot_jgroup['joint_names'], idxs = np.unique(np.concatenate((tot_jgroup['joint_names'], jgroup['joint_names'])), return_index=True)

			for key, value in jgroup.items():

				if key == "joint_names": continue
				
				unique_values, indices = np.unique(np.concatenate((tot_jgroup[key], value)), return_index=True)
				tot_jgroup[key] = np.concatenate((tot_jgroup[key], value))[idxs]

		return tot_jgroup

	def get_total_field_at_eff(self, eef: EEFPoint):
		"""Return the total field an EEF is subject to across tasks.
		
		Args:
			eef (EEFPoint): the desired EEF to compute the total desired force at
		Returns:
			effect (np.NDArray): the 6D (translation, rotation) desired force summed across all tasks operating on `eef`
		"""

		effect = np.zeros(6)

		for cntrlr in self.controllers:
			if not isinstance(cntrlr, IDController):
				continue

			if not eef == cntrlr.eef:
				continue

			effect += cntrlr.task(eef, self.data.qvel)

		return effect

	
class SmoothMultiController(MultiController):
	"""Smooth the control signal with a low-pass filter."""

	def __init__(self, env: me.MIMoEnv, alpha: float = 0.5, gravity_compensation_on: bool = True):
		super().__init__(env, gravity_compensation_on)
		self.alpha = alpha
		self.prev_ctrl = np.zeros((self.env.model.nu), dtype=np.float64)

	def step(self, qact=None):
		ctrl = super().step(qact)
		
		ctrl = self.alpha * ctrl + (1 - self.alpha) * self.prev_ctrl
		self.prev_ctrl = ctrl

		return ctrl