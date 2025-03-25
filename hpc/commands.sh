#!/bin/bash

function qifun() {

            ssh $(qstat -f $1 | grep exec_host | cut -f 7 -d " " | cut -f 1 -d "/") cat /var/spool/pbs/spool/$1*

}
function qhfun() {

            ssh -t $(qstat -f $1 | grep exec_host | cut -f 7 -d " " | cut -f 1 -d "/") htop -u $USER

}
function qnfun() {

            ssh -t $(qstat -f $1 | grep exec_host | cut -f 7 -d " " | cut -f 1 -d "/") nvidia-smi

}

alias qi="qifun"
alias qh="qhfun"
alias qn="qnfun"