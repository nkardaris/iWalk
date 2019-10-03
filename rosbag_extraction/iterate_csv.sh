#!/sbin/bash

while IFS=, read -r col1 col2
do
    if [ $col1 != 'TIMESTAMPS' ]; then
        #echo $col1 #"I got:$col1|$col2"
        SRT_PATH=$col1
        echo $SRT_PATH
        bash extract_multi.sh $SRT_PATH
    fi
done
