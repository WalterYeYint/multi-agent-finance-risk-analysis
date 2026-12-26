# CloudFront → ALB (HTTP) → backend tasks.
#
# The origin hop is plain HTTP: HTTPS would need an ACM cert + DNS name for the
# ALB itself. It is locked down instead: the security group admits only
# CloudFront's IP ranges, and the listener forwards only requests carrying a
# random header that only our distribution sends (everything else gets 403).

resource "random_password" "origin_verify" {
  length  = 32
  special = false
}

resource "aws_lb" "backend" {
  name               = "${var.project}-alb"
  load_balancer_type = "application"
  security_groups    = [aws_security_group.alb.id]
  subnets            = data.aws_subnets.default.ids
  idle_timeout       = 120 # matches gunicorn's --timeout
}

resource "aws_lb_target_group" "backend" {
  name                 = "${var.project}-backend"
  port                 = 8000
  protocol             = "HTTP"
  target_type          = "ip" # awsvpc tasks
  vpc_id               = data.aws_vpc.default.id
  deregistration_delay = 30

  health_check {
    path                = "/api/health"
    matcher             = "200"
    interval            = 15
    healthy_threshold   = 2
    unhealthy_threshold = 3
  }
}

resource "aws_lb_listener" "http" {
  load_balancer_arn = aws_lb.backend.arn
  port              = 80
  protocol          = "HTTP"

  default_action {
    type = "fixed-response"
    fixed_response {
      content_type = "text/plain"
      message_body = "Forbidden"
      status_code  = "403"
    }
  }
}

resource "aws_lb_listener_rule" "from_cloudfront" {
  listener_arn = aws_lb_listener.http.arn
  priority     = 1

  condition {
    http_header {
      http_header_name = "X-Origin-Verify"
      values           = [random_password.origin_verify.result]
    }
  }

  action {
    type             = "forward"
    target_group_arn = aws_lb_target_group.backend.arn
  }
}
