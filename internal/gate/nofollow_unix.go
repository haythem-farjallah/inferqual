//go:build unix

package gate

import "syscall"

const oNoFollow = syscall.O_NOFOLLOW
