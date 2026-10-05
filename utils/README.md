# Utils

This is a collection of bash scripts providing some utility function that
manage the data.

`mount_data.sh`: mounts the original data from the IIT NAS into the root  directory. You need access to the NAS to see the data. There is a small chance you are not me and, therefore, you cannot access the data.

`rm_incomplete_trajectories.sh`: after mounting or downloading some trajectory dataset, this allows to identify incomplete folders (e.g. due to missing config files, usually caused by errors during the collection process) and automatically removes them.

`toy4k_cleanup.sh`: given a local directory containing the Toys4K dataset, this script checks a subset of models to see if they are correctly loaded by MuJoCo. The verification process is not particularly robust or efficient, and simply loads multiple simulation instances with different seeds, resulting in the instantiation of a subset of objects. If errors relating to the 3D models are encountered during the simulation, these are reported to the command line.