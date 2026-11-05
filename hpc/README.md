### Transfer individual files from/to franklin

```bash
rsync ./<fileloc> franklin01:/work/$USER/perla/<fileloc>
```



### Useful SLURM commands

**Run script**

```bash
sbatch hpc/run_collect.sh
```

**Check running jobs status**

```bash
squeue
```

**Check done job resource usage**

```bash
jobstats <jobid>
```
