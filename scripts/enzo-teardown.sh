#!/usr/bin/env bash
set -euo pipefail

PROFILE="${ROXENE_PROFILE:-minikube}"
REMOTE="${ROXENE_REMOTE:-joexner@enzo.local}"
DIR="${ROXENE_HOSTPATH_DIR:-/tmp/hostpath-provisioner/roxene}"

kubectl delete -k k8s/overlays/enzo.local --ignore-not-found
ssh -o BatchMode=yes "$REMOTE" "minikube -p ${PROFILE} ssh -- sudo rm -rf $DIR"
names=$(kubectl get pv -o custom-columns=NAME:.metadata.name,CLAIMNS:.spec.claimRef.namespace | awk 'NR>1 && $2=="roxene" {print $1}')
if [ -n "$names" ]; then kubectl delete pv $names; fi
