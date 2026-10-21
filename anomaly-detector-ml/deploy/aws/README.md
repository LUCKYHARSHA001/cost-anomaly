# Restricted ECS Fargate staging/demo preparation

This is a **staging/demo scaffold**, not a production deployment. The image
loads the checked-in synthetic model and data artifacts. It must not be used for
real alerts or operational decisions. `APP_ENV=production` remains fail-closed.

## What this scaffold provides

- A non-root Python container with only application code and model artifacts.
- `APP_ENV=staging`, so interactive API docs/OpenAPI are disabled.
- A readiness health check on `/health/ready`.
- A one-worker Fargate task definition and CloudWatch Logs configuration.
- No task role permissions for the application.

The task definition starts with 1 vCPU and 4 GiB RAM as a staging test point,
not a load-tested production size. Adjust after realistic resource and latency
tests. Dependency versions are not locked, the image is not signed, and the
checked-in model artifacts are synthetic and unsigned.

## Required AWS setup before running a task

1. Choose the AWS region and create/use a staging account and private VPC.
2. Create private subnets, an ECR repository, a CloudWatch log group, and an
   ECS task execution role with only the permissions needed to pull this image
   and write its logs. Do not grant the application task role permissions
   unless a reviewed feature requires them.
3. Create a Fargate cluster and ECS service. Set `assignPublicIp` to `DISABLED`.
   Attach only private subnets and a task security group that accepts TCP 8000
   solely from an approved internal load-balancer security group.
4. Do not expose the task or an unauthenticated load balancer to public or
   untrusted networks. This API has no authentication or authorization. The
   internal VPC/API Gateway/ALB proposal has not been approved; select and
   validate authenticated TLS ingress and caller authorization before routing
   user traffic.
5. Set the image URI, task execution role ARN, and AWS region in
   `ecs-task-definition.staging.json`. Create the CloudWatch log group before
   launching the task.

## Build and register (from PowerShell)

Install and configure Docker and AWS CLI locally, and authenticate through your
organization's approved AWS identity flow. Never put AWS keys in this
repository, task definition, or chat.

```powershell
Set-Location 'C:\path\to\anomaly-detector-ml'
docker build --tag cloud-cost-anomaly:staging .
aws ecr get-login-password --region <region> | docker login --username AWS --password-stdin <account>.dkr.ecr.<region>.amazonaws.com
docker tag cloud-cost-anomaly:staging <account>.dkr.ecr.<region>.amazonaws.com/<repository>:staging
docker push <account>.dkr.ecr.<region>.amazonaws.com/<repository>:staging
```

Replace placeholders in the task definition and register it:

```powershell
aws ecs register-task-definition --cli-input-json file://deploy/aws/ecs-task-definition.staging.json
```

Create/run the service only after private subnet, security-group, logging, and
internal ingress controls have been reviewed. Verify `/health/ready`, then
exercise both endpoints with synthetic/demo requests. Do not interpret the
results as validated production predictions.

## Not provided / production blockers

This scaffold does not provision a VPC, ALB, API Gateway, authentication,
authorization, WAF/rate limiting, TLS certificate, secrets, global request
limits, hard attribution deadline, autoscaling, dashboards/alerts, backups,
signed image/artifact provenance, or a CI/staging release pipeline. Those
require approved AWS architecture, security/operations owners, and policy
decisions. Do not switch to production mode or remove the startup guard until
the remaining checklist in `docs/productionready.txt` is completed and signed
off.
