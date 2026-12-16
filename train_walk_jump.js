const fs = require('fs');
const planckModule = require('planck-js');
const planck = planckModule.default || planckModule;
const Vec2 = planck.Vec2;

const ARENA_COUNT = Number(process.env.ARENA_COUNT || 32);
const EPISODE_STEPS = Number(process.env.EPISODE_STEPS || 480);
const TARGET_GENS = Number(process.env.TARGET_GENS || 999999);
const LOCOMOTION_MODE = process.env.LOCOMOTION_MODE || 'mixed'; // 'walk_jump' | 'parkour' | 'mixed'
const IMITATION_START = Number(process.env.IMITATION_START || 0.65);
const IMITATION_MIN = Number(process.env.IMITATION_MIN || 0.15);
const PRETRAIN_STEPS = Number(process.env.PRETRAIN_STEPS || 4000);

const MAX_RUNTIME_HOURS = Number(process.env.MAX_RUNTIME_HOURS || 5);
const MAX_RUNTIME_MS = MAX_RUNTIME_HOURS * 60 * 60 * 1000;

const ALPHA_BRAIN_FILE = './brain_alpha.json';
const OMEGA_BRAIN_FILE = './brain_omega.json';

const CAT_ENV        = 0x0001;
const CAT_ALPHA_BODY = 0x0002;
const CAT_OMEGA_BODY = 0x0004;

const clamp = (v, min, max) => Math.max(min, Math.min(max, v));

function gaussianRandom() {
    let u = 0, v = 0;
    while (u === 0) u = Math.random();
    while (v === 0) v = Math.random();
    return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

class DeepNeuralNetwork {
    constructor(layerSizes, weights = null) {
        this.sizes = layerSizes;
        this.weights = [];
        this.biases = [];

        if (weights) {
            this.weights = JSON.parse(JSON.stringify(weights.w));
            this.biases = JSON.parse(JSON.stringify(weights.b));
        } else {
            for (let i = 0; i < layerSizes.length - 1; i++) {
                const rows = layerSizes[i + 1];
                const cols = layerSizes[i];
                const scale = Math.sqrt(2 / (cols + rows));
                this.weights.push(
                    Array.from({ length: rows }, () =>
                        Array.from({ length: cols }, () => (Math.random() * 2 - 1) * scale)
                    )
                );
                this.biases.push(Array.from({ length: rows }, () => 0));
            }
        }
    }

    predict(inputs) {
        let act = inputs;
        for (let l = 0; l < this.weights.length; l++) {
            const next = new Array(this.weights[l].length);
            const isLast = l === this.weights.length - 1;
            for (let r = 0; r < this.weights[l].length; r++) {
                let sum = this.biases[l][r];
                const row = this.weights[l][r];
                for (let c = 0; c < row.length; c++) sum += row[c] * act[c];
                if (isLast) {
                    next[r] = Math.tanh(sum);
                } else {
                    const z = clamp(sum, -10, 10);
                    next[r] = z / (1 + Math.exp(-z));
                }
            }
            act = next;
        }
        return act;
    }

    trainSupervised(inputs, targets, lr = 0.012) {
        const activations = [inputs];
        const preActs = [];
        let act = inputs;

        for (let l = 0; l < this.weights.length; l++) {
            const zArr = new Array(this.weights[l].length);
            const aArr = new Array(this.weights[l].length);
            const isLast = l === this.weights.length - 1;
            for (let r = 0; r < this.weights[l].length; r++) {
                let sum = this.biases[l][r];
                const row = this.weights[l][r];
                for (let c = 0; c < row.length; c++) sum += row[c] * act[c];
                zArr[r] = sum;
                if (isLast) {
                    aArr[r] = Math.tanh(sum);
                } else {
                    const z = clamp(sum, -10, 10);
                    aArr[r] = z / (1 + Math.exp(-z));
                }
            }
            preActs.push(zArr);
            activations.push(aArr);
            act = aArr;
        }

        const L = this.weights.length;
        let delta = new Array(this.sizes[L]);
        const outAct = activations[L];
        for (let r = 0; r < delta.length; r++) {
            delta[r] = clamp((outAct[r] - targets[r]) * (1 - outAct[r] * outAct[r]), -1.5, 1.5);
        }

        for (let l = L - 1; l >= 0; l--) {
            const prevAct = activations[l];
            const prevDelta = l > 0 ? new Array(this.sizes[l]).fill(0) : null;
            for (let r = 0; r < this.weights[l].length; r++) {
                const d = delta[r];
                this.biases[l][r] -= lr * d;
                const row = this.weights[l][r];
                for (let c = 0; c < row.length; c++) {
                    if (prevDelta) prevDelta[c] += row[c] * d;
                    row[c] -= lr * d * prevAct[c];
                }
            }
            if (prevDelta) {
                const zPrev = preActs[l - 1];
                for (let c = 0; c < prevDelta.length; c++) {
                    const z = clamp(zPrev[c], -10, 10);
                    const sig = 1 / (1 + Math.exp(-z));
                    prevDelta[c] = clamp(prevDelta[c] * (sig * (1 + z * (1 - sig))), -1.5, 1.5);
                }
                delta = prevDelta;
            }
        }
    }

    static antitheticPair(parent, sigma = 0.14) {
        const pos = new DeepNeuralNetwork(parent.sizes, parent.exportData());
        const neg = new DeepNeuralNetwork(parent.sizes, parent.exportData());
        for (let l = 0; l < parent.weights.length; l++) {
            for (let r = 0; r < parent.weights[l].length; r++) {
                const nb = gaussianRandom() * sigma;
                pos.biases[l][r] += nb;
                neg.biases[l][r] -= nb;
                for (let c = 0; c < parent.weights[l][r].length; c++) {
                    const nw = gaussianRandom() * sigma;
                    pos.weights[l][r][c] += nw;
                    neg.weights[l][r][c] -= nw;
                }
            }
        }
        return [pos, neg];
    }

    static crossoverAndMutate(p1, p2, rate = 0.14, power = 0.18) {
        const child = new DeepNeuralNetwork(p1.sizes, p1.exportData());
        for (let l = 0; l < child.weights.length; l++) {
            for (let r = 0; r < child.weights[l].length; r++) {
                if (Math.random() < 0.5) child.biases[l][r] = p2.biases[l][r];
                if (Math.random() < rate) child.biases[l][r] += gaussianRandom() * power;
                for (let c = 0; c < child.weights[l][r].length; c++) {
                    if (Math.random() < 0.5) child.weights[l][r][c] = p2.weights[l][r][c];
                    if (Math.random() < rate) child.weights[l][r][c] += gaussianRandom() * power;
                }
            }
        }
        return child;
    }

    exportData() {
        return { sizes: this.sizes, w: this.weights, b: this.biases };
    }
}

class LocomotionTeacher {
    static computeAction(radar, phase, step, torsoLean, velX) {
        const sinL = Math.sin(phase);
        const cosL = Math.cos(phase);
        const sinR = Math.sin(phase + Math.PI);
        const cosR = Math.cos(phase + Math.PI);

        const obstacleAhead = radar[0] > 0.08 || radar[1] > 0.08;
        const pitAhead = radar[1] < -0.40 || radar[2] < -0.50;
        const needJump = obstacleAhead || pitAhead;

        const runBoost = needJump ? 1.0 : 0.94;
        const leanFwd = clamp(torsoLean * 0.78 + (needJump ? -0.10 : 0.08), -0.35, 0.35);

        let hipL   = runBoost * 0.68 * sinL + leanFwd;
        let kneeL  = cosL > 0 ? -0.92 * cosL : 0.52;
        let ankleL = -0.38 * sinL - clamp(torsoLean * 0.5, -0.3, 0.3);

        let hipR   = runBoost * 0.68 * sinR + leanFwd;
        let kneeR  = cosR > 0 ? -0.92 * cosR : 0.52;
        let ankleR = -0.38 * sinR - clamp(torsoLean * 0.5, -0.3, 0.3);

        if (needJump) {
            const jumpPulse = Math.sin(step * 0.30);
            if (jumpPulse > 0.05) {
                hipL = 0.78; kneeL = -0.95; ankleL = 0.38;
                hipR = 0.56; kneeR = -0.74; ankleR = 0.38;
            } else {
                hipL = 0.45; kneeL = -0.55;
                hipR = 0.45; kneeR = -0.55;
            }
        }

        const shldL  = -0.55 * sinL + 0.12;
        const elbowL = 0.45 + 0.25 * Math.max(0, -sinL);
        const shldR  = -0.55 * sinR + 0.12;
        const elbowR = 0.45 + 0.25 * Math.max(0, -sinR);

        const speedErr = clamp((3.2 - velX) * 0.30, -0.5, 0.9);

        return [
            clamp(hipL, -1, 1), clamp(kneeL, -1, 1), clamp(ankleL, -1, 1),
            clamp(hipR, -1, 1), clamp(kneeR, -1, 1), clamp(ankleR, -1, 1),
            clamp(shldL, -1, 1), clamp(elbowL, -1, 1),
            clamp(shldR, -1, 1), clamp(elbowR, -1, 1),
            clamp(speedErr, -1, 1)
        ];
    }
}

class WalkerStickman {
    constructor(world, x, y, direction, brain, isAlpha) {
        this.world = world;
        this.dir = direction;
        this.brain = brain;
        this.isAlpha = isAlpha;

        this.fitness = 0;
        this.startX = x;
        this.maxReachedX = 0;
        this.fallen = false;
        this.lastSupportFoot = null;
        this.doubleStanceFrames = 0;
        this.gaitPhase = isAlpha ? 0 : Math.PI * 0.5;

        const groupIndex = isAlpha ? -1 : -2;
        const bodyCat = isAlpha ? CAT_ALPHA_BODY : CAT_OMEGA_BODY;
        const limbFilter = {
            filterGroupIndex: groupIndex,
            filterCategoryBits: bodyCat,
            filterMaskBits: CAT_ENV
        };

        this.torso = world.createDynamicBody({ position: Vec2(x, y), linearDamping: 0.12, angularDamping: 0.65 });
        this.torso.createFixture(planck.Box(0.11, 0.36), { density: 2.2, friction: 0.6, ...limbFilter });

        this.head = world.createDynamicBody({ position: Vec2(x, y + 0.54), angularDamping: 0.45 });
        this.head.createFixture(planck.Circle(0.16), { density: 0.8, friction: 0.4, ...limbFilter });
        world.createJoint(planck.RevoluteJoint({ enableLimit: true, lowerAngle: -0.22, upperAngle: 0.22, enableMotor: true, maxMotorTorque: 22 }, this.torso, this.head, Vec2(x, y + 0.38)));

        const makePart = (px, py, hw, hh, density, friction = 0.9) => {
            const b = world.createDynamicBody({ position: Vec2(px, py), linearDamping: 0.10, angularDamping: 0.35 });
            b.createFixture(planck.Box(hw, hh), { density, friction, ...limbFilter });
            return b;
        };

        this.thighL = makePart(x - 0.02, y - 0.56, 0.068, 0.22, 1.6);
        this.shinL  = makePart(x - 0.02, y - 0.98, 0.056, 0.22, 1.3);
        this.footL  = makePart(x - 0.02 + 0.05 * direction, y - 1.22, 0.13, 0.035, 1.7, 3.0);

        this.thighR = makePart(x + 0.02, y - 0.56, 0.068, 0.22, 1.6);
        this.shinR  = makePart(x + 0.02, y - 0.98, 0.056, 0.22, 1.3);
        this.footR  = makePart(x + 0.02 + 0.05 * direction, y - 1.22, 0.13, 0.035, 1.7, 3.0);

        this.armUL = makePart(x - 0.03 * direction, y + 0.16, 0.052, 0.19, 0.8);
        this.armLL = makePart(x - 0.03 * direction, y - 0.18, 0.046, 0.18, 0.7);
        this.armUR = makePart(x + 0.04 * direction, y + 0.16, 0.052, 0.19, 0.8);
        this.armLR = makePart(x + 0.04 * direction, y - 0.18, 0.046, 0.18, 0.7);

        const hipLim   = direction > 0 ? [-0.58, 0.98] : [-0.98, 0.58];
        const kneeLim  = direction > 0 ? [-2.00, 0.02] : [-0.02, 2.00];
        const ankleLim = [-0.45, 0.45];
        const shldLim  = direction > 0 ? [-0.95, 1.60] : [-1.60, 0.95];
        const elbowLim = direction > 0 ? [0.05, 1.90]  : [-1.90, -0.05];

        this.jointSpecs = [
            { j: this.makeJoint(this.torso, this.thighL, Vec2(x - 0.02, y - 0.34), hipLim[0], hipLim[1], 145), lim: hipLim,   kp: 17, kd: 1.4, maxSpd: 11 },
            { j: this.makeJoint(this.thighL, this.shinL, Vec2(x - 0.02, y - 0.78), kneeLim[0], kneeLim[1], 125), lim: kneeLim,  kp: 19, kd: 1.5, maxSpd: 13 },
            { j: this.makeJoint(this.shinL, this.footL,  Vec2(x - 0.02, y - 1.20), ankleLim[0], ankleLim[1], 80), lim: ankleLim, kp: 20, kd: 1.6, maxSpd: 9 },
            { j: this.makeJoint(this.torso, this.thighR, Vec2(x + 0.02, y - 0.34), hipLim[0], hipLim[1], 145), lim: hipLim,   kp: 17, kd: 1.4, maxSpd: 11 },
            { j: this.makeJoint(this.thighR, this.shinR, Vec2(x + 0.02, y - 0.78), kneeLim[0], kneeLim[1], 125), lim: kneeLim,  kp: 19, kd: 1.5, maxSpd: 13 },
            { j: this.makeJoint(this.shinR, this.footR,  Vec2(x + 0.02, y - 1.20), ankleLim[0], ankleLim[1], 80), lim: ankleLim, kp: 20, kd: 1.6, maxSpd: 9 },
            { j: this.makeJoint(this.torso, this.armUL,  Vec2(x - 0.03 * direction, y + 0.30), shldLim[0], shldLim[1], 65),   lim: shldLim,  kp: 14, kd: 1.2, maxSpd: 9 },
            { j: this.makeJoint(this.armUL, this.armLL,  Vec2(x - 0.03 * direction, y - 0.02), elbowLim[0], elbowLim[1], 55), lim: elbowLim, kp: 15, kd: 1.2, maxSpd: 10 },
            { j: this.makeJoint(this.torso, this.armUR,  Vec2(x + 0.04 * direction, y + 0.30), shldLim[0], shldLim[1], 65),   lim: shldLim,  kp: 14, kd: 1.2, maxSpd: 9 },
            { j: this.makeJoint(this.armUR, this.armLR,  Vec2(x + 0.04 * direction, y - 0.02), elbowLim[0], elbowLim[1], 55), lim: elbowLim, kp: 15, kd: 1.2, maxSpd: 10 }
        ];
    }

    makeJoint(bodyA, bodyB, anchor, lower, upper, maxTorque) {
        return this.world.createJoint(planck.RevoluteJoint({
            enableLimit: true, lowerAngle: lower, upperAngle: upper, enableMotor: true, maxMotorTorque: maxTorque
        }, bodyA, bodyB, anchor));
    }

    scanTerrain(terrainSampler) {
        const px = this.torso.getPosition().x;
        const py = this.torso.getPosition().y;
        return [0.45, 0.95, 1.55, 2.25, 3.0].map(dist => clamp((terrainSampler(px + dist * this.dir) - (py - 1.2)) / 2.0, -2, 2));
    }

    buildInputs(terrainSampler) {
        const pos = this.torso.getPosition();
        const vel = this.torso.getLinearVelocity();
        const headY = this.head.getPosition().y;
        const groundY = terrainSampler(pos.x);
        const footLOnGround = this.footL.getContactList() !== null ? 1 : 0;
        const footROnGround = this.footR.getContactList() !== null ? 1 : 0;
        const radar = this.scanTerrain(terrainSampler);

        const inputs = [
            (pos.y - groundY) / 2.0, this.torso.getAngle() / Math.PI, this.torso.getAngularVelocity() / 5.0,
            (vel.x * this.dir) / 5.0, vel.y / 5.0, (headY - groundY) / 2.2,
            footLOnGround, footROnGround,
            Math.sin(this.gaitPhase), Math.cos(this.gaitPhase),
            Math.sin(this.gaitPhase + Math.PI), Math.cos(this.gaitPhase + Math.PI),
            ((this.footL.getPosition().x - pos.x) * this.dir) / 1.0,
            ((this.footR.getPosition().x - pos.x) * this.dir) / 1.0,
            (this.footL.getPosition().y - groundY) / 1.0,
            (this.footR.getPosition().y - groundY) / 1.0,
            ...radar
        ];

        for (const spec of this.jointSpecs) {
            inputs.push(spec.j.getJointAngle() / Math.PI, spec.j.getJointSpeed() / 8.0);
        }
        return { inputs, radar, footLOnGround, footROnGround };
    }

    thinkAndAct(terrainSampler, step, imitationWeight) {
        const pos = this.torso.getPosition();
        const vel = this.torso.getLinearVelocity();
        const headY = this.head.getPosition().y;
        const groundY = terrainSampler(pos.x);

        if (this.fallen || pos.y < -1.5 || (headY - groundY) < 1.0) {
            if (!this.fallen) {
                this.fallen = true;
                this.fitness -= 40;
                this.jointSpecs.forEach(s => s.j.enableMotor(false));
            }
            return;
        }

        const forwardVel = vel.x * this.dir;
        const { inputs, radar, footLOnGround, footROnGround } = this.buildInputs(terrainSampler);
        const nnOut = this.brain.predict(inputs);
        const teacherOut = LocomotionTeacher.computeAction(radar, this.gaitPhase, step, this.torso.getAngle() * this.dir, forwardVel);

        if (imitationWeight > 0.05 && Math.random() < 0.35) {
            this.brain.trainSupervised(inputs, teacherOut, 0.004 * imitationWeight);
        }

        const blended = nnOut.map((v, i) => clamp(v * (1 - imitationWeight) + teacherOut[i] * imitationWeight, -1, 1));
        const cadence = 0.16 + Math.max(0, blended[10]) * 0.09;
        this.gaitPhase += cadence;

        const balanceCorr = clamp(this.torso.getAngle() * this.dir * 0.85, -0.45, 0.45);
        const canonicalCmds = [
            clamp(blended[0] + balanceCorr, -1, 1),
            clamp(blended[1], -1, 1),
            clamp(blended[2] - balanceCorr * 0.7, -1, 1),
            clamp(blended[3] + balanceCorr, -1, 1),
            clamp(blended[4], -1, 1),
            clamp(blended[5] - balanceCorr * 0.7, -1, 1),
            clamp(blended[6], -1, 1),
            clamp(blended[7], -1, 1),
            clamp(blended[8], -1, 1),
            clamp(blended[9], -1, 1)
        ];

        for (let i = 0; i < this.jointSpecs.length; i++) {
            const spec = this.jointSpecs[i];
            const normTarget = canonicalCmds[i] * this.dir;
            const mid = (spec.lim[0] + spec.lim[1]) * 0.5;
            const half = (spec.lim[1] - spec.lim[0]) * 0.5;
            const targetAngle = mid + normTarget * half;
            const motorVel = clamp((targetAngle - spec.j.getJointAngle()) * spec.kp - spec.j.getJointSpeed() * spec.kd, -spec.maxSpd, spec.maxSpd);
            spec.j.setMotorSpeed(motorVel);
        }

        const heightAboveGround = headY - groundY;
        this.fitness += heightAboveGround >= 1.50 ? 0.25 : -(1.50 - heightAboveGround) * 0.7;
        this.fitness -= Math.abs(this.torso.getAngle()) * 0.12;

        if (footLOnGround === 1 && footROnGround === 0) {
            if (this.lastSupportFoot === 'R' && forwardVel > 0.25) this.fitness += 4.5;
            this.lastSupportFoot = 'L';
            this.doubleStanceFrames = 0;
        } else if (footROnGround === 1 && footLOnGround === 0) {
            if (this.lastSupportFoot === 'L' && forwardVel > 0.25) this.fitness += 4.5;
            this.lastSupportFoot = 'R';
            this.doubleStanceFrames = 0;
        } else if (footLOnGround === 1 && footROnGround === 1) {
            this.doubleStanceFrames++;
            if (this.doubleStanceFrames > 18 && Math.abs(forwardVel) > 0.2) this.fitness -= 0.35;
        }

        const progress = (pos.x - this.startX) * this.dir;
        if (progress > this.maxReachedX) {
            this.fitness += (progress - this.maxReachedX) * 26.0;
            this.maxReachedX = progress;
        }
        this.fitness += Math.max(0, forwardVel) * 0.55;
        if (footLOnGround === 0 && footROnGround === 0 && pos.y > groundY + 1.38) {
            this.fitness += 0.35;
        }
    }
}

const INPUT_SIZE = 36;
const ARCH = [INPUT_SIZE, 64, 48, 32, 11];

function loadBrainFile(filePath, label) {
    if (fs.existsSync(filePath)) {
        try {
            const data = JSON.parse(fs.readFileSync(filePath, 'utf8'));
            if (data.pop?.[0]?.sizes?.[0] === INPUT_SIZE) {
                console.log(`[${label}] Nap nao tu ${filePath} (Gen ${data.generation})`);
                const pop = data.pop.map(b => new DeepNeuralNetwork(b.sizes, b));
                while (pop.length < ARENA_COUNT) {
                    pop.push(DeepNeuralNetwork.crossoverAndMutate(pop[0], pop[Math.min(1, pop.length - 1)], 0.14, 0.18));
                }
                return { generation: data.generation || 1, pop: pop.slice(0, ARENA_COUNT), stats: data.stats || [] };
            }
        } catch (_) {}
    }
    return { generation: 1, pop: Array.from({ length: ARENA_COUNT }, () => new DeepNeuralNetwork(ARCH)), stats: [] };
}

let stateAlpha = loadBrainFile(ALPHA_BRAIN_FILE, 'Alpha');
let stateOmega = loadBrainFile(OMEGA_BRAIN_FILE, 'Omega');

function saveBrains() {
    const dump = (st) => JSON.stringify({
        generation: st.generation,
        pop: st.pop.map(b => b.exportData()),
        stats: st.stats
    });
    fs.writeFileSync(ALPHA_BRAIN_FILE, dump(stateAlpha));
    fs.writeFileSync(OMEGA_BRAIN_FILE, dump(stateOmega));
}

function buildLocomotionWorld(courseType, brainA, brainO) {
    const world = planck.World({ gravity: Vec2(0, -15.5) });
    const ground = world.createBody();
    const addBox = (cx, cy, hw, hh, friction = 2.5) => ground.createFixture(planck.Box(hw, hh, Vec2(cx, cy), 0), { friction, filterCategoryBits: CAT_ENV, filterMaskBits: 0xFFFF });
    const addSlope = (x1, y1, x2, y2, friction = 2.5) => ground.createFixture(planck.Edge(Vec2(x1, y1), Vec2(x2, y2)), { friction, filterCategoryBits: CAT_ENV, filterMaskBits: 0xFFFF });

    addBox(-8.2, 3.5, 0.2, 4.0);
    addBox(8.2, 3.5, 0.2, 4.0);

    let terrainSampler = () => 0;

    if (courseType === 'walk_jump') {
        addBox(-5.5, -0.5, 2.6, 0.5, 2.5);
        addSlope(-2.9, 0, -1.2, 0.5, 2.5);
        addSlope(-1.2, 0.5, 0.6, 0, 2.5);
        addBox(4.3, -0.5, 3.8, 0.5, 2.5);
        addBox(1.9, 0.24, 0.24, 0.24, 1.8);
        addBox(4.4, 0.32, 0.26, 0.32, 1.8);
        terrainSampler = (x) => {
            if (x >= -2.9 && x <= -1.2) return ((x + 2.9) / 1.7) * 0.5;
            if (x > -1.2 && x <= 0.6) return 0.5 - ((x + 1.2) / 1.8) * 0.5;
            if (Math.abs(x - 1.9) < 0.32) return 0.48;
            if (Math.abs(x - 4.4) < 0.35) return 0.64;
            return 0;
        };
    } else {
        const platforms = [
            { cx: -5.4, cy: -0.3, hw: 1.6, hh: 0.3 },
            { cx: -2.4, cy: 0.12, hw: 1.05, hh: 0.3 },
            { cx: 0.3,  cy: 0.48, hw: 1.05, hh: 0.3 },
            { cx: 3.1,  cy: 0.22, hw: 1.1, hh: 0.3 },
            { cx: 6.0,  cy: 0.58, hw: 1.5, hh: 0.3 }
        ];
        platforms.forEach(p => addBox(p.cx, p.cy, p.hw, p.hh, 2.5));
        terrainSampler = (x) => {
            for (const p of platforms) if (x >= p.cx - p.hw && x <= p.cx + p.hw) return p.cy + p.hh;
            return -4.0;
        };
    }

    return {
        world,
        terrainSampler,
        alpha: new WalkerStickman(world, -6.2, 1.38, 1, brainA, true),
        omega: new WalkerStickman(world, -5.2, 1.38, 1, brainO, false)
    };
}

function evolveSingleBrain(state, scores) {
    const ranked = state.pop.map((brain, idx) => ({ brain, score: scores[idx] })).sort((a, b) => b.score - a.score);
    const nextGen = [
        new DeepNeuralNetwork(ARCH, ranked[0].brain.exportData()),
        new DeepNeuralNetwork(ARCH, ranked[1].brain.exportData())
    ];
    for (let k = 0; k < 8; k++) {
        const [p, n] = DeepNeuralNetwork.antitheticPair(ranked[k % 4].brain, k < 4 ? 0.10 : 0.22);
        nextGen.push(p, n);
    }
    while (nextGen.length < ARENA_COUNT) {
        nextGen.push(DeepNeuralNetwork.crossoverAndMutate(
            ranked[Math.floor(Math.random() * 4)].brain,
            ranked[Math.floor(Math.random() * 6)].brain,
            0.14, 0.18
        ));
    }
    state.stats.push({ gen: state.generation, score: Number(ranked[0].score.toFixed(1)) });
    if (state.stats.length > 40) state.stats.shift();
    state.pop = nextGen;
    state.generation++;
    return ranked[0].score;
}

if (PRETRAIN_STEPS > 0 && stateAlpha.generation === 1 && stateOmega.generation === 1) {
    for (let it = 0; it < PRETRAIN_STEPS; it++) {
        const phase = Math.random() * Math.PI * 2;
        const radar = [
            Math.random() < 0.25 ? 0.25 : 0,
            Math.random() < 0.25 ? (Math.random() < 0.5 ? 0.35 : -0.75) : 0,
            0, 0, 0
        ];
        const targetOut = LocomotionTeacher.computeAction(radar, phase, it, 0, 1.5);
        const fakeInput = new Array(INPUT_SIZE).fill(0);
        fakeInput[0] = 0.7; fakeInput[5] = 0.72;
        fakeInput[8] = Math.sin(phase); fakeInput[9] = Math.cos(phase);
        fakeInput[10] = Math.sin(phase + Math.PI); fakeInput[11] = Math.cos(phase + Math.PI);
        for (let r = 0; r < 5; r++) fakeInput[16 + r] = radar[r];

        stateAlpha.pop[0].trainSupervised(fakeInput, targetOut, 0.012);
        stateOmega.pop[0].trainSupervised(fakeInput, targetOut, 0.012);
    }
    for (let i = 1; i < ARENA_COUNT; i++) {
        stateAlpha.pop[i] = DeepNeuralNetwork.crossoverAndMutate(stateAlpha.pop[0], stateAlpha.pop[0], 0.15, 0.08);
        stateOmega.pop[i] = DeepNeuralNetwork.crossoverAndMutate(stateOmega.pop[0], stateOmega.pop[0], 0.15, 0.08);
    }
}

const startGen = stateAlpha.generation;
const t0 = Date.now();
const deadline = t0 + MAX_RUNTIME_MS;

console.log(`Bat dau ca toc do cao tu Gen ${startGen} (ARENA=${ARENA_COUNT}, STEPS=${EPISODE_STEPS}, tu ngat sau ${MAX_RUNTIME_HOURS}h)...`);

for (let g = 0; g < TARGET_GENS; g++) {
    if (Date.now() >= deadline) {
        console.log(`Cham moc ${MAX_RUNTIME_HOURS}h -> tu ngat de luu nao va mo phien moi!`);
        break;
    }

    const decay = Math.min(1, (stateAlpha.generation - 1) / 80);
    const curImitation = Math.max(IMITATION_MIN, IMITATION_START * (1 - decay) + IMITATION_MIN * decay);

    const courseType = LOCOMOTION_MODE === 'mixed'
        ? (g % 2 === 0 ? 'walk_jump' : 'parkour')
        : LOCOMOTION_MODE;

    const arenas = Array.from({ length: ARENA_COUNT }, (_, i) =>
        buildLocomotionWorld(courseType, stateAlpha.pop[i], stateOmega.pop[i])
    );

    for (let step = 0; step < EPISODE_STEPS; step++) {
        for (const a of arenas) {
            a.alpha.thinkAndAct(a.terrainSampler, step, curImitation);
            a.omega.thinkAndAct(a.terrainSampler, step, curImitation);
            a.world.step(1 / 60, 8, 4);
        }
    }

    const bestA = evolveSingleBrain(stateAlpha, arenas.map(a => a.alpha.fitness));
    const bestO = evolveSingleBrain(stateOmega, arenas.map(a => a.omega.fitness));

    if ((g + 1) % 10 === 0 || g === TARGET_GENS - 1 || Date.now() >= deadline) {
        saveBrains();
        const elapsedMin = ((Date.now() - t0) / 60000).toFixed(1);
        console.log(`[${courseType}] Gen ${stateAlpha.generation} | Alpha: ${bestA.toFixed(1)} | Omega: ${bestO.toFixed(1)} | im=${curImitation.toFixed(2)} | ${elapsedMin}m`);
    }
}

saveBrains();
console.log(`Xong ca (${startGen} -> ${stateAlpha.generation})!`);
