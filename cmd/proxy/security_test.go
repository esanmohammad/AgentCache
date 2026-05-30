package main

import (
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/pem"
	"io"
	"log/slog"
	"math/big"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func discardLog() *slog.Logger { return slog.New(slog.NewTextHandler(io.Discard, nil)) }

// writeSelfSignedCA writes a self-signed CA certificate PEM to a temp file and
// returns its path (enough for the mTLS ClientCAs assertion; no handshake needed).
func writeSelfSignedCA(t *testing.T) string {
	t.Helper()
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	tmpl := &x509.Certificate{
		SerialNumber:          big.NewInt(1),
		Subject:               pkix.Name{CommonName: "test-ca"},
		NotBefore:             time.Unix(0, 0),
		NotAfter:              time.Unix(1<<31-1, 0),
		IsCA:                  true,
		KeyUsage:              x509.KeyUsageCertSign,
		BasicConstraintsValid: true,
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &key.PublicKey, key)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "ca.pem")
	if err := os.WriteFile(path, pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der}), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestBuildServerTLSConfig(t *testing.T) {
	t.Run("plain TLS sets a minimum version, no client auth", func(t *testing.T) {
		cfg := testConfig(t)
		cfg.Server.TLS.Enabled = true
		cfg.Server.TLS.CertFile = "cert.pem" // only read by ListenAndServeTLS (run), not buildServer
		cfg.Server.TLS.KeyFile = "key.pem"
		srv, _, shutdown, err := buildServer(cfg, discardLog())
		if err != nil {
			t.Fatal(err)
		}
		defer shutdown()
		if srv.TLSConfig == nil || srv.TLSConfig.MinVersion != tls.VersionTLS12 {
			t.Fatalf("TLSConfig = %+v, want MinVersion TLS1.2", srv.TLSConfig)
		}
		if srv.TLSConfig.ClientAuth != tls.NoClientCert {
			t.Errorf("plain TLS must not require a client cert, got ClientAuth=%v", srv.TLSConfig.ClientAuth)
		}
	})

	t.Run("mTLS requires and verifies a client cert", func(t *testing.T) {
		cfg := testConfig(t)
		cfg.Server.TLS.Enabled = true
		cfg.Server.TLS.CertFile = "cert.pem" // server cert still required for mTLS
		cfg.Server.TLS.KeyFile = "key.pem"
		cfg.Server.TLS.ClientCAFile = writeSelfSignedCA(t)
		srv, _, shutdown, err := buildServer(cfg, discardLog())
		if err != nil {
			t.Fatal(err)
		}
		defer shutdown()
		if srv.TLSConfig == nil || srv.TLSConfig.ClientAuth != tls.RequireAndVerifyClientCert {
			t.Fatalf("mTLS must set RequireAndVerifyClientCert, got %+v", srv.TLSConfig)
		}
		if srv.TLSConfig.ClientCAs == nil {
			t.Error("mTLS must install the client CA pool")
		}
	})

	t.Run("a bad client CA file fails fast at boot", func(t *testing.T) {
		cfg := testConfig(t)
		cfg.Server.TLS.Enabled = true
		cfg.Server.TLS.CertFile = "cert.pem"
		cfg.Server.TLS.KeyFile = "key.pem"
		cfg.Server.TLS.ClientCAFile = filepath.Join(t.TempDir(), "does-not-exist.pem")
		if _, _, _, err := buildServer(cfg, discardLog()); err == nil {
			t.Error("a missing client CA file must fail buildServer")
		}
	})

	t.Run("TLS enabled without cert/key fails fast at boot", func(t *testing.T) {
		cfg := testConfig(t)
		cfg.Server.TLS.Enabled = true // cert_file/key_file empty
		if _, _, _, err := buildServer(cfg, discardLog()); err == nil {
			t.Error("TLS enabled with empty cert/key must fail buildServer")
		}
	})
}

func TestBuildServerEncryptionWiring(t *testing.T) {
	t.Run("valid key boots", func(t *testing.T) {
		cfg := testConfig(t)
		cfg.Security.Encryption.Enabled = true
		cfg.Security.Encryption.Key = strings.Repeat("ab", 32) // 64 hex = 32 bytes
		srv, _, shutdown, err := buildServer(cfg, discardLog())
		if err != nil {
			t.Fatalf("encryption-enabled boot failed: %v", err)
		}
		defer shutdown()
		if srv == nil {
			t.Fatal("nil server")
		}
	})

	t.Run("a bad key fails fast at boot", func(t *testing.T) {
		cfg := testConfig(t)
		cfg.Security.Encryption.Enabled = true
		cfg.Security.Encryption.Key = "tooshort"
		if _, _, _, err := buildServer(cfg, discardLog()); err == nil {
			t.Error("a malformed encryption key must fail buildServer")
		}
	})
}
