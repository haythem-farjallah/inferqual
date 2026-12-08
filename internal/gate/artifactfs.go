package gate

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
)

// SafeDirFS returns an fs.FS rooted at dir that refuses symbolic links: the
// root is resolved once, every path component below it is checked with
// Lstat, the final component is opened with O_NOFOLLOW where the platform
// supports it, and only regular files can be opened.
func SafeDirFS(dir string) (fs.FS, error) {
	abs, err := filepath.Abs(dir)
	if err != nil {
		return nil, err
	}
	root, err := filepath.EvalSymlinks(abs)
	if err != nil {
		return nil, err
	}
	if fi, err := os.Stat(root); err != nil {
		return nil, err
	} else if !fi.IsDir() {
		return nil, fmt.Errorf("artifact root %s is not a directory", dir)
	}
	return safeDir(root), nil
}

type safeDir string

var errSymlink = errors.New("symbolic links are not allowed in artifact paths")

func (d safeDir) Open(name string) (fs.File, error) {
	fail := func(err error) (fs.File, error) { return nil, &fs.PathError{Op: "open", Path: name, Err: err} }
	if !fs.ValidPath(name) || name == "." {
		return fail(fs.ErrInvalid)
	}
	p := string(d)
	parts := strings.Split(name, "/")
	for i, part := range parts {
		p = filepath.Join(p, part)
		fi, err := os.Lstat(p)
		if err != nil {
			return fail(unwrapPathError(err))
		}
		if fi.Mode()&fs.ModeSymlink != 0 {
			return fail(errSymlink)
		}
		// Refuse devices and FIFOs before opening: opening a FIFO blocks.
		if i == len(parts)-1 && !fi.Mode().IsRegular() {
			return fail(errors.New("not a regular file"))
		}
	}
	f, err := os.OpenFile(p, os.O_RDONLY|oNoFollow, 0)
	if err != nil {
		return fail(unwrapPathError(err))
	}
	fi, err := f.Stat()
	if err != nil || !fi.Mode().IsRegular() {
		f.Close()
		return fail(errors.New("not a regular file"))
	}
	return f, nil
}
