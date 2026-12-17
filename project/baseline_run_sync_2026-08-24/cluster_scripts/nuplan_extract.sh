#!/bin/bash
#SBATCH --job-name=nuplan-extract
#SBATCH --partition=long
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=/home/hpc/%u/logs/nuplan-extract-%j.out

set -euo pipefail

ZIPS=/projects/csail/p01-crowd/data/nuplan_zips
DATA=/projects/csail/p01-crowd/data/nuplan/dataset

mkdir -p $DATA/nuplan-v1.1/splits/{mini,trainval,test} $DATA/maps

cd $ZIPS

unzip -q -o nuplan-maps-v1.1.zip -d $DATA/maps &

unzip -q -o -j nuplan-v1.1_mini.zip -d $DATA/nuplan-v1.1/splits/mini &
unzip -q -o -j nuplan-v1.1_test.zip -d $DATA/nuplan-v1.1/splits/test &
unzip -q -o -j nuplan-v1.1_val.zip  -d $DATA/nuplan-v1.1/splits/trainval &
for f in nuplan-v1.1_train_*.zip; do
    unzip -q -o -j "$f" -d $DATA/nuplan-v1.1/splits/trainval &
done
wait

if [ -d "$DATA/maps/nuplan-maps-v1.0" ]; then
    mv $DATA/maps/nuplan-maps-v1.0/* $DATA/maps/
    rmdir $DATA/maps/nuplan-maps-v1.0
fi

echo "== verification =="
echo "maps:";      ls $DATA/maps | head
echo "mini:";      ls $DATA/nuplan-v1.1/splits/mini | head -3
echo "mini count:";     ls $DATA/nuplan-v1.1/splits/mini | wc -l
echo "trainval count:"; ls $DATA/nuplan-v1.1/splits/trainval | wc -l
echo "test count:";     ls $DATA/nuplan-v1.1/splits/test | wc -l
echo "DONE $(date)"
