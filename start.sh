#!/bin/bash

kill $(cat service9400.pid)

nohup python service9400.py &
echo $! > service9400.pid

