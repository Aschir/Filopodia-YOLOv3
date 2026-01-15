#!/bin/bash

#Vinzent Aschir 26.09.2025: list all the files in a dir 

if [ "$#" -ne 1 ] ; then
    echo "Usage: working_dir"
    printf "Your input was: 1. (working_dir) = $1 \n"
    exit 1
fi

wd_dir=$1
ac_dir=$(pwd)
cd $wd_dir
list=`ls` 
cd $ac_dir
echo "$list" > list-custom_rot-label.txt
grep -E "^R[[:digit:]]_P[[:digit:]]*_[[:digit:]]*.txt" list-custom_rot-label.txt > list-custom-label.txt
