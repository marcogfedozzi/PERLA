
from typing import Dict, Tuple

from perla.behaviors.prereaching import PrereachingBehavior
from perla.behaviors.grasp import GraspBehavior
from perla.control.utils import JointGroup
import mimoEnv.utils as me_utils
from torch import nn, Tensor

class CoordinatedPolicy(nn.Module):
	"""The default actor that generates a control signal to an observations using the Prereaching and Grasp behavior.
	"""

	def __init__(self, 
			  env,
			  prereaching: PrereachingBehavior,
			  grasping: Dict[str, GraspBehavior],
			  reference_body: str):

		super().__init__()

		self.env = env
		
		self.prereach: PrereachingBehavior = prereaching(env=env)

		# -- Grasp Reflex -- #

		self.grasp: Dict[str, GraspBehavior] = {}

		self.ref_bid = me_utils.get_body_id(env.model, body_name=reference_body)

		for k, _grasp in grasping.items():
			self.grasp[k] = _grasp(env=env)
			

	def forward(self, img_left: Tensor, img_right: Tensor) -> Tuple[Tensor, Dict[str, Tensor]]:

		ctrl = self.prereach.step(img_left, img_right)

		for _grasp in self.grasp.values():
			ctrl += _grasp.step()

		return ctrl, self.relative_target_pose
	
	@property
	def active_joints(self) -> JointGroup:
		return self.prereach.controller.active_joints

	def _rel_xpos(self, xpos):
		return me_utils.world_pos_to_body(self.env.data, xpos, self.ref_bid)
	
	def _rel_xquat(self, xquat):
		return me_utils.world_quat_to_body(self.env.data, xquat, self.ref_bid)
	
	@property
	def relative_target_pose(self):
		"""The pose of the attention target with respect to the reference body.
		
		Returns:
			r (dict[str, dict[str, np.NDArray]]): the relative pose
		"""

		r = self.prereach.targets_pose.copy()
		for k, v in r.items():
			v["xpos"] = self._rel_xpos(v["xpos"])
			v["xquat"] = self._rel_xquat(v["xquat"])

		return r